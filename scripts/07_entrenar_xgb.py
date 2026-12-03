"""Entrena y valida el backend XGBoost usando exclusivamente dev.csv."""

import hashlib
import json
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from sklearn.multiclass import OneVsRestClassifier

from safechat.config import ARTIFACTS_DIR, DATA_DIR, PROJECT_ROOT, TECNICAS
from safechat.preprocesador import COLS_VAR

SEED = 42
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_CACHE = (
    DATA_DIR
    / "interim"
    / "embeddings_paraphrase-multilingual-MiniLM-L12-v2.npz"
)
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
MANIFEST_PATH = ARTIFACTS_DIR / "manifest.json"
TRIALS_PATH = PROJECT_ROOT / "results" / "optuna_trials.csv"
REPORT_PATH = PROJECT_ROOT / "results" / "xgb_cv.md"


def cargar_o_generar_embeddings(textos: list[str]) -> np.ndarray:
    """Reutiliza la caché existente y añade los textos de dev que falten."""
    EMBEDDING_CACHE.parent.mkdir(parents=True, exist_ok=True)
    embeddings: dict[str, np.ndarray] = {}
    if EMBEDDING_CACHE.exists():
        with np.load(EMBEDDING_CACHE, allow_pickle=False) as cache:
            embeddings.update(
                (str(texto), np.asarray(vector, dtype=np.float32))
                for texto, vector in zip(cache["textos"], cache["embeddings"])
            )

    faltantes = [texto for texto in dict.fromkeys(textos) if texto not in embeddings]
    if faltantes:
        modelo = SentenceTransformer(MODEL_NAME, device="cpu")
        vectores = modelo.encode(
            faltantes,
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        embeddings.update(
            (texto, np.asarray(vector, dtype=np.float32))
            for texto, vector in zip(faltantes, vectores)
        )

    textos_cache = list(embeddings)
    vectores_cache = np.stack([embeddings[texto] for texto in textos_cache])
    temporal = EMBEDDING_CACHE.with_suffix(".tmp")
    try:
        with temporal.open("wb") as archivo:
            np.savez_compressed(
                archivo,
                textos=np.asarray(textos_cache, dtype=np.str_),
                embeddings=vectores_cache,
            )
        temporal.replace(EMBEDDING_CACHE)
    finally:
        if temporal.exists():
            temporal.unlink()

    return np.stack([embeddings[texto] for texto in textos])


def crear_matriz(textos: list[str], variables: np.ndarray) -> object:
    vectores_texto = cargar_o_generar_embeddings(textos)
    return hstack(
        [csr_matrix(vectores_texto), csr_matrix(variables)],
        format="csr",
        dtype=np.float32,
    )


def crear_modelo_riesgo(parametros: dict[str, object]) -> XGBClassifier:
    return XGBClassifier(
        **parametros,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=SEED,
        n_jobs=-1,
    )


def sha256_archivo(ruta: Path) -> str:
    digest = hashlib.sha256()
    with ruta.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            digest.update(bloque)
    return digest.hexdigest()


def main() -> None:
    ruta_dev = DATA_DIR / "processed" / "dev.csv"
    dataframe = pd.read_csv(ruta_dev)
    columnas_requeridas = {
        "texto_norm",
        "etiqueta_riesgo",
        "grupo",
        *COLS_VAR,
        *TECNICAS,
    }
    faltantes = columnas_requeridas.difference(dataframe.columns)
    if faltantes:
        raise ValueError(f"{ruta_dev} no contiene las columnas: {sorted(faltantes)}")
    if dataframe.empty or dataframe[list(columnas_requeridas)].isna().any().any():
        raise ValueError("dev.csv debe contener datos completos para entrenar.")

    textos = dataframe["texto_norm"].astype(str).tolist()
    variables = dataframe.loc[:, COLS_VAR].to_numpy(dtype=np.float32)
    X = crear_matriz(textos, variables)
    encoder = LabelEncoder()
    y = encoder.fit_transform(dataframe["etiqueta_riesgo"].astype(str))
    grupos = dataframe["grupo"].astype(str).to_numpy()
    y_tecnicas = dataframe.loc[:, TECNICAS].to_numpy(dtype=np.int8)

    splitter = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=SEED,
    )
    folds = list(splitter.split(X, y, groups=grupos))

    def objetivo(trial: optuna.Trial) -> float:
        parametros = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.3, log=True
            ),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            ),
        }
        puntuaciones = []
        for indices_train, indices_validacion in folds:
            modelo = crear_modelo_riesgo(parametros)
            pesos = compute_sample_weight("balanced", y[indices_train])
            modelo.fit(
                X[indices_train],
                y[indices_train],
                sample_weight=pesos,
            )
            predicciones = modelo.predict(X[indices_validacion])
            puntuaciones.append(
                f1_score(
                    y[indices_validacion],
                    predicciones,
                    average="macro",
                    zero_division=0,
                )
            )
        trial.set_user_attr("fold_scores", puntuaciones)
        return float(np.mean(puntuaciones))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    estudio = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    estudio.optimize(objetivo, n_trials=30, show_progress_bar=True)

    mejor_trial = estudio.best_trial
    puntuaciones_cv = mejor_trial.user_attrs["fold_scores"]
    media_cv = float(np.mean(puntuaciones_cv))
    desviacion_cv = float(np.std(puntuaciones_cv))
    mejores_parametros = dict(mejor_trial.params)

    modelo_riesgo = crear_modelo_riesgo(mejores_parametros)
    pesos_completos = compute_sample_weight("balanced", y)
    modelo_riesgo.fit(X, y, sample_weight=pesos_completos)

    modelo_tecnicas = OneVsRestClassifier(
        XGBClassifier(
            **mejores_parametros,
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=-1,
        )
    )
    modelo_tecnicas.fit(X, y_tecnicas)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    PROJECT_ROOT.joinpath("results").mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "modelo_riesgo": modelo_riesgo,
            "modelo_tecnicas": modelo_tecnicas,
            "label_encoder": encoder,
        },
        MODEL_PATH,
    )
    hash_modelo = sha256_archivo(MODEL_PATH)

    manifest = {
        "cols_var": COLS_VAR,
        "embedding_model": MODEL_NAME,
        "versions": {
            "python": sys.version.split()[0],
            **{
                paquete: version(distribucion)
                for paquete, distribucion in (
                    ("numpy", "numpy"),
                    ("pandas", "pandas"),
                    ("scikit-learn", "scikit-learn"),
                    ("xgboost", "xgboost"),
                    ("optuna", "optuna"),
                    ("sentence-transformers", "sentence-transformers"),
                    ("joblib", "joblib"),
                )
            },
        },
        "best_params": mejores_parametros,
        "macro_f1_cv_mean": media_cv,
        "macro_f1_cv_std": desviacion_cv,
        "date": datetime.now(timezone.utc).isoformat(),
        "model_sha256": hash_modelo,
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    estudio.trials_dataframe().to_csv(TRIALS_PATH, index=False, encoding="utf-8")

    REPORT_PATH.write_text(
        "\n".join(
            [
                "# Validación cruzada del backend XGBoost",
                "",
                "- Datos: `data/processed/dev.csv`.",
                "- Validación: `StratifiedGroupKFold(n_splits=3, shuffle=True, "
                "random_state=42)`.",
                "- Métrica: macro-F1 promedio por fold; pesos de clase balanceados "
                "en cada fold de entrenamiento.",
                f"- Macro-F1 promedio CV: **{media_cv:.6f}**.",
                f"- Desviación estándar entre folds: **{desviacion_cv:.6f}**.",
                "",
                "## Mejor configuración",
                "",
                "```json",
                json.dumps(mejores_parametros, ensure_ascii=False, indent=2),
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Macro-F1 CV: {media_cv:.6f} +/- {desviacion_cv:.6f}")
    print(f"Modelo: {MODEL_PATH}")
    print(f"Manifiesto: {MANIFEST_PATH}")
    print(f"Trials: {TRIALS_PATH}")
    print(f"Reporte: {REPORT_PATH}")


if __name__ == "__main__":
    main()
