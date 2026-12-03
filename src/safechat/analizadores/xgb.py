"""Backend local XGBoost para clasificación de mensajes."""

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer

from safechat.config import ARTIFACTS_DIR, TECNICAS
from safechat.preprocesador import COLS_VAR, normalizar

from .base import Analizador


class XGBAnalyzer(Analizador):
    nombre = "xgboost"

    def __init__(self, artifacts_dir: Path | None = None) -> None:
        directorio = artifacts_dir or ARTIFACTS_DIR
        ruta_modelo = directorio / "model.joblib"
        ruta_manifest = directorio / "manifest.json"
        manifest = json.loads(ruta_manifest.read_text(encoding="utf-8"))

        if manifest.get("cols_var") != COLS_VAR:
            raise ValueError(
                "El orden de COLS_VAR no coincide con artifacts/manifest.json."
            )

        hash_esperado = manifest.get("model_sha256")
        hash_real = self._sha256(ruta_modelo)
        if hash_real != hash_esperado:
            raise ValueError(
                "El SHA-256 de model.joblib no coincide con artifacts/manifest.json."
            )

        bundle = joblib.load(ruta_modelo)
        claves = {"modelo_riesgo", "modelo_tecnicas", "label_encoder"}
        if not isinstance(bundle, dict) or not claves.issubset(bundle):
            raise ValueError("model.joblib no contiene los modelos esperados.")

        self._modelo_riesgo = bundle["modelo_riesgo"]
        self._modelo_tecnicas = bundle["modelo_tecnicas"]
        self._label_encoder = bundle["label_encoder"]
        self._modelo_embeddings = None
        self._nombre_modelo_embeddings = manifest["embedding_model"]

    @staticmethod
    def _sha256(ruta: Path) -> str:
        digest = hashlib.sha256()
        with ruta.open("rb") as archivo:
            for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
                digest.update(bloque)
        return digest.hexdigest()

    def _embeddings(self, texto_norm: str) -> np.ndarray:
        if self._modelo_embeddings is None:
            self._modelo_embeddings = SentenceTransformer(
                self._nombre_modelo_embeddings,
                device="cpu",
            )
        vector = self._modelo_embeddings.encode(
            [texto_norm],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vector, dtype=np.float32)

    def clasificar(
        self,
        texto_anon: str,
        variables: dict[str, Any],
    ) -> dict[str, Any]:
        texto_norm = normalizar(texto_anon)
        vector_variables = np.asarray(
            [[variables[columna] for columna in COLS_VAR]],
            dtype=np.float32,
        )
        X = hstack(
            [csr_matrix(self._embeddings(texto_norm)), csr_matrix(vector_variables)],
            format="csr",
            dtype=np.float32,
        )

        probabilidades_riesgo = self._modelo_riesgo.predict_proba(X)[0]
        indice_riesgo = int(np.argmax(probabilidades_riesgo))
        probabilidades_tecnicas = self._modelo_tecnicas.predict_proba(X)[0]
        return {
            "riesgo": str(
                self._label_encoder.inverse_transform([indice_riesgo])[0]
            ),
            "tecnicas": [
                tecnica
                for tecnica, probabilidad in zip(TECNICAS, probabilidades_tecnicas)
                if probabilidad >= 0.5
            ],
            "tipo_fraude": None,
            "evidencias": [],
            "confianza": float(np.max(probabilidades_riesgo)),
        }
