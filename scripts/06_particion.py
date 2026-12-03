"""Selecciona ejemplos few-shot y crea la particion agrupada de dev/test."""

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from safechat.config import ARTIFACTS_DIR, DATA_DIR, PROJECT_ROOT, RIESGOS, TECNICAS

SEMILLA = 42
NUM_SPLITS = 5
FEWSHOT_SELECCION = {
    "fs_000021": [
        "me puedes prestar 20",
        "no tengo ni efectivo ni datos pa la app",
    ],
    "fs_000024": ["nos vemos a las 7 en el sitio de siempre"],
    "fs_000030": ["ya llegue aca donde la abuela"],
    "fs_000032": ["su transaccion por cajero automatico fue exitosa"],
    "fs_000041": [
        "restricciones temporales",
        "transacciones inusuales detectadas en las últimas horas",
    ],
    "fs_000042": [
        "bloqueo preventivo por motivos de seguridad operativa institucional"
    ],
    "fs_000061": [
        "https://tracking.example",
        "Puede verificar la guía asignada ingresando a",
    ],
    "fs_000081": [
        "me robaron el celular ayer",
        "este nuevo numero xq por el viejo ya no respondo",
    ],
    "fs_000001": [
        "soy de soporte técnico de WhatsApp",
        "el código de seis dígitos",
    ],
    "fs_000006": [
        "la plataforma me pide un intermediario",
        "el código de seis números",
    ],
    "fs_000101": [
        "préstamo que tanto necesitaba para la cirugía de mi mamá",
        "una póliza de seguro inmediata para liberarlo hoy mismo",
    ],
    "fs_000105": [
        "el préstamo para comprar los medicamentos de los niños",
        "Si no consignamos esa suma en una hora",
    ],
}


def cargar_csv(ruta: Path, columnas: set[str]) -> pd.DataFrame:
    dataframe = pd.read_csv(ruta)
    faltantes = columnas.difference(dataframe.columns)
    if faltantes:
        raise ValueError(f"{ruta} no contiene las columnas: {sorted(faltantes)}")
    return dataframe


def seleccionar_fewshot(pool: pd.DataFrame) -> list[dict[str, object]]:
    if pool["id"].duplicated().any():
        raise ValueError("fewshot_pool.csv contiene ids duplicados.")
    por_id = pool.set_index("id", drop=False)
    seleccionados: list[dict[str, object]] = []

    for identificador, evidencias in FEWSHOT_SELECCION.items():
        if identificador not in por_id.index:
            raise ValueError(f"No se encontró el ejemplo few-shot {identificador}.")
        fila = por_id.loc[identificador]
        texto = str(fila["texto_anon"])
        if not texto.strip():
            raise ValueError(f"{identificador} no tiene texto_anon.")
        faltantes = [evidencia for evidencia in evidencias if evidencia not in texto]
        if faltantes:
            raise ValueError(
                f"Evidencia no literal en {identificador}: {faltantes}"
            )

        tecnicas = [
            tecnica
            for tecnica in TECNICAS
            if bool(fila[tecnica])
        ]
        tipo_fraude = fila["tipo_fraude"]
        if pd.isna(tipo_fraude) or not str(tipo_fraude).strip():
            tipo_fraude = None
        seleccionados.append(
            {
                "texto_anon": texto,
                "riesgo": str(fila["etiqueta_riesgo"]),
                "tecnicas": tecnicas,
                "tipo_fraude": tipo_fraude,
                "evidencias": evidencias,
                "grupo": str(fila["grupo"]),
            }
        )

    por_riesgo = Counter(ejemplo["riesgo"] for ejemplo in seleccionados)
    if any(por_riesgo[riesgo] != 4 for riesgo in RIESGOS):
        raise ValueError(f"Se requieren 4 ejemplos por riesgo; recibido: {por_riesgo}.")
    tecnicas_cubiertas = {
        tecnica
        for ejemplo in seleccionados
        for tecnica in ejemplo["tecnicas"]
    }
    if tecnicas_cubiertas != set(TECNICAS):
        raise ValueError(
            "La selección no cubre todas las técnicas: "
            f"{sorted(tecnicas_cubiertas)}."
        )
    return seleccionados


def crear_reporte(
    total_dataset: int,
    dev: pd.DataFrame,
    test: pd.DataFrame,
    grupos_fewshot: set[str],
    origenes: list[str],
) -> str:
    lineas = [
        "# Partición de datos",
        "",
        f"- Filas de `dataset.csv`: **{total_dataset}**.",
        (
            f"- Test externo: **{len(test)}** filas "
            f"({100 * len(test) / total_dataset:.2f}% del total)."
        ),
        "- Método: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, "
        "fold 1 como test.",
        "- El test queda reservado para el Paso 9.",
    ]

    for nombre, dataframe in (("Dev", dev), ("Test", test)):
        lineas.extend(
            [
                "",
                f"## {nombre}",
                "",
                f"- Filas: **{len(dataframe)}**.",
                f"- Grupos únicos: **{dataframe['grupo'].nunique()}**.",
                "",
                "### Distribución por clase",
                "",
                "| Clase | Cantidad | Porcentaje |",
                "|---|---:|---:|",
            ]
        )
        for riesgo in RIESGOS:
            cantidad = int(dataframe["etiqueta_riesgo"].eq(riesgo).sum())
            porcentaje = 100 * cantidad / len(dataframe) if len(dataframe) else 0
            lineas.append(f"| {riesgo} | {cantidad} | {porcentaje:.2f}% |")

        lineas.extend(
            [
                "",
                "### Distribución por origen",
                "",
                "| Origen | Cantidad | Porcentaje |",
                "|---|---:|---:|",
            ]
        )
        for origen in origenes:
            cantidad = int(dataframe["origen"].astype(str).eq(origen).sum())
            porcentaje = 100 * cantidad / len(dataframe) if len(dataframe) else 0
            lineas.append(f"| {origen} | {cantidad} | {porcentaje:.2f}% |")

    grupos_dev = set(dev["grupo"].astype(str))
    grupos_test = set(test["grupo"].astype(str))
    intersecciones = [
        ("Dev ∩ Test", grupos_dev & grupos_test),
        ("Dev ∩ Few-shot", grupos_dev & grupos_fewshot),
        ("Test ∩ Few-shot", grupos_test & grupos_fewshot),
    ]
    lineas.extend(
        [
            "",
            "## Verificación de grupos",
            "",
            f"- Grupos few-shot: **{len(grupos_fewshot)}**.",
            "",
            "| Intersección | Resultado |",
            "|---|---|",
        ]
    )
    lineas.extend(
        f"| {nombre} | {'VACÍA' if not grupos else ', '.join(sorted(grupos))} |"
        for nombre, grupos in intersecciones
    )
    return "\n".join(lineas) + "\n"


def main() -> None:
    ruta_dataset = DATA_DIR / "processed" / "dataset.csv"
    ruta_pool = DATA_DIR / "processed" / "fewshot_pool.csv"
    ruta_dev = DATA_DIR / "processed" / "dev.csv"
    ruta_test = DATA_DIR / "processed" / "test.csv"
    ruta_fewshot = ARTIFACTS_DIR / "prompts" / "fewshot.json"
    ruta_reporte = PROJECT_ROOT / "results" / "particion.md"

    columnas_dataset = {"etiqueta_riesgo", "origen", "grupo"}
    columnas_pool = {
        "id",
        "texto_anon",
        "etiqueta_riesgo",
        "tipo_fraude",
        "grupo",
        *TECNICAS,
    }
    dataset = cargar_csv(ruta_dataset, columnas_dataset)
    pool = cargar_csv(ruta_pool, columnas_pool)
    if dataset.empty or dataset["grupo"].isna().any():
        raise ValueError("dataset.csv debe tener filas y grupos no vacíos.")
    if dataset["etiqueta_riesgo"].isna().any():
        raise ValueError("dataset.csv contiene riesgos vacíos.")
    total_original = len(dataset)

    ejemplos_fewshot = seleccionar_fewshot(pool)
    grupos_fewshot = {ejemplo["grupo"] for ejemplo in ejemplos_fewshot}
    dataset = dataset.loc[
        ~dataset["grupo"].astype(str).isin(grupos_fewshot)
    ].reset_index(drop=True)
    if dataset.empty:
        raise ValueError("No quedan filas para particionar tras excluir few-shot.")

    splitter = StratifiedGroupKFold(
        n_splits=NUM_SPLITS,
        shuffle=True,
        random_state=SEMILLA,
    )
    indices_dev, indices_test = next(
        splitter.split(
            dataset,
            dataset["etiqueta_riesgo"],
            groups=dataset["grupo"],
        )
    )
    dev = dataset.iloc[indices_dev].reset_index(drop=True)
    test = dataset.iloc[indices_test].reset_index(drop=True)
    grupos_dev = set(dev["grupo"].astype(str))
    grupos_test = set(test["grupo"].astype(str))
    intersecciones = {
        "dev/test": grupos_dev & grupos_test,
        "dev/few-shot": grupos_dev & grupos_fewshot,
        "test/few-shot": grupos_test & grupos_fewshot,
    }
    no_vacias = {
        nombre: sorted(grupos)
        for nombre, grupos in intersecciones.items()
        if grupos
    }
    if no_vacias:
        raise ValueError(f"Se detectó fuga de grupos: {no_vacias}")

    proporcion_test = len(test) / total_original
    if not 0.15 <= proporcion_test <= 0.25:
        raise ValueError(
            f"El test representa {proporcion_test:.2%} del dataset; "
            "se requiere entre 15% y 25%."
        )

    ruta_dev.parent.mkdir(parents=True, exist_ok=True)
    ruta_fewshot.parent.mkdir(parents=True, exist_ok=True)
    ruta_reporte.parent.mkdir(parents=True, exist_ok=True)
    dev.to_csv(ruta_dev, index=False, encoding="utf-8")
    test.to_csv(ruta_test, index=False, encoding="utf-8")
    ruta_fewshot.write_text(
        json.dumps(ejemplos_fewshot, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    reporte = crear_reporte(
        total_original,
        dev,
        test,
        grupos_fewshot,
        sorted(dataset["origen"].astype(str).unique()),
    )
    ruta_reporte.write_text(reporte, encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(reporte, end="")


if __name__ == "__main__":
    main()
