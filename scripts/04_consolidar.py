"""Consolida, preprocesa y deduplica los lotes de SafeChat."""

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from safechat.config import DATA_DIR, PROJECT_ROOT, RIESGOS, TECNICAS
from safechat.preprocesador import COLS_VAR, preprocesar

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
UMBRAL_COSENO = 0.95
COLUMNAS_DATASET = [
    "id",
    "texto_mensaje",
    "etiqueta_riesgo",
    *TECNICAS,
    "tipo_fraude",
    "origen",
    "etiqueta_fuente",
    "grupo",
    "texto_anon",
    "texto_norm",
    *COLS_VAR,
]
RUTAS_LOTES = {
    "sintetico": DATA_DIR / "interim" / "sinteticos",
    "publico": DATA_DIR / "interim" / "publicos",
}
CACHE_EMBEDDINGS = (
    DATA_DIR
    / "interim"
    / "embeddings_paraphrase-multilingual-MiniLM-L12-v2.npz"
)


def crear_fila(registro: dict[str, Any], origen: str, archivo: Path) -> dict[str, Any]:
    if origen == "sintetico":
        texto = registro.get("texto")
        etiqueta_fuente = "especificacion"
    else:
        texto = registro.get("texto_traducido")
        etiqueta_fuente = "llm"

    fila: dict[str, Any] = {
        "texto_mensaje": texto,
        "etiqueta_riesgo": registro.get("etiqueta_riesgo"),
        **{tecnica: bool(registro.get(tecnica, False)) for tecnica in TECNICAS},
        "tipo_fraude": registro.get("tipo_fraude"),
        "origen": origen,
        "etiqueta_fuente": etiqueta_fuente,
        "grupo": str(registro.get("grupo") or archivo.stem),
    }
    return fila


def cargar_registros() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    registros: list[dict[str, Any]] = []
    for origen, directorio in RUTAS_LOTES.items():
        if not directorio.exists():
            continue
        for archivo in sorted(directorio.glob("*.json")):
            contenido = json.loads(archivo.read_text(encoding="utf-8"))
            if not isinstance(contenido, list):
                raise ValueError(f"{archivo} debe contener una lista JSON.")
            for registro in contenido:
                if not isinstance(registro, dict):
                    raise ValueError(f"{archivo} contiene un registro no válido.")
                registros.append(crear_fila(registro, origen, archivo))

    aceptados: list[dict[str, Any]] = []
    pocos_ejemplos: list[dict[str, Any]] = []
    eliminados_vacios: Counter[tuple[str, str]] = Counter()
    for fila in registros:
        grupo = str(fila["grupo"])
        destino = pocos_ejemplos if grupo.startswith("fewshot_") else aceptados
        texto = fila["texto_mensaje"]
        if not isinstance(texto, str) or not texto.strip():
            eliminados_vacios[(str(fila["etiqueta_riesgo"]), str(fila["origen"]))] += 1
            continue
        try:
            texto_anon, texto_norm, variables = preprocesar(texto)
        except ValueError:
            eliminados_vacios[(str(fila["etiqueta_riesgo"]), str(fila["origen"]))] += 1
            continue
        fila["texto_anon"] = texto_anon
        fila["texto_norm"] = texto_norm
        fila.update(variables)
        destino.append(fila)

    return aceptados + pocos_ejemplos, list(eliminados_vacios.elements())


def deduplicar_exactos(
    filas: list[dict[str, Any]],
    eliminados: Counter[tuple[str, str]],
) -> list[dict[str, Any]]:
    vistos: set[str] = set()
    conservados = []
    for fila in filas:
        clave = str(fila["texto_norm"])
        if clave in vistos:
            eliminados[(str(fila["etiqueta_riesgo"]), str(fila["origen"]))] += 1
            continue
        vistos.add(clave)
        conservados.append(fila)
    return conservados


def cargar_o_generar_embeddings(textos: list[str]) -> dict[str, np.ndarray]:
    CACHE_EMBEDDINGS.parent.mkdir(parents=True, exist_ok=True)
    embeddings: dict[str, np.ndarray] = {}
    if CACHE_EMBEDDINGS.exists():
        with np.load(CACHE_EMBEDDINGS, allow_pickle=False) as cache:
            nombres = cache["textos"].tolist()
            vectores = cache["embeddings"]
            embeddings.update(
                (str(texto), vector)
                for texto, vector in zip(nombres, vectores)
            )

    faltantes = [texto for texto in dict.fromkeys(textos) if texto not in embeddings]
    if faltantes:
        modelo = SentenceTransformer(MODEL_NAME, device="cpu")
        vectores_nuevos = modelo.encode(
            faltantes,
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        embeddings.update(
            (texto, np.asarray(vector, dtype=np.float32))
            for texto, vector in zip(faltantes, vectores_nuevos)
        )

    textos_cache = list(embeddings)
    vectores_cache = np.stack([embeddings[texto] for texto in textos_cache])
    temporal = CACHE_EMBEDDINGS.with_suffix(".tmp")
    try:
        with temporal.open("wb") as archivo:
            np.savez_compressed(
                archivo,
                textos=np.asarray(textos_cache, dtype=np.str_),
                embeddings=vectores_cache,
            )
        temporal.replace(CACHE_EMBEDDINGS)
    finally:
        if temporal.exists():
            temporal.unlink()
    return embeddings


def deduplicar_casi_duplicados(
    filas: list[dict[str, Any]],
    embeddings: dict[str, np.ndarray],
    eliminados: Counter[tuple[str, str]],
) -> list[dict[str, Any]]:
    conservados: list[dict[str, Any]] = []
    if not filas:
        return conservados

    vectores = np.stack(
        [embeddings[str(fila["texto_norm"])] for fila in filas]
    )
    similitudes = vectores @ vectores.T
    indices_conservados: list[int] = []
    for indice, fila in enumerate(filas):
        if indices_conservados:
            if float(similitudes[indice, indices_conservados].max()) > UMBRAL_COSENO:
                eliminados[(str(fila["etiqueta_riesgo"]), str(fila["origen"]))] += 1
                continue
        conservados.append(fila)
        indices_conservados.append(indice)
    return conservados


def contar_eliminados_por_filtro(
    filas: list[dict[str, Any]],
    eliminados_vacios: list[Any],
) -> tuple[dict[str, Counter[tuple[str, str]]], list[dict[str, Any]], list[dict[str, Any]]]:
    pocos_ejemplos = [
        fila for fila in filas if str(fila["grupo"]).startswith("fewshot_")
    ]
    principales = [
        fila for fila in filas if not str(fila["grupo"]).startswith("fewshot_")
    ]
    eliminados: dict[str, Counter[tuple[str, str]]] = {
        "vacios_o_invalidos": Counter(eliminados_vacios),
        "duplicados_exactos": Counter(),
        "casi_duplicados": Counter(),
    }
    principales = deduplicar_exactos(
        principales,
        eliminados["duplicados_exactos"],
    )
    pocos_ejemplos = deduplicar_exactos(
        pocos_ejemplos,
        eliminados["duplicados_exactos"],
    )

    textos = [
        str(fila["texto_norm"])
        for fila in principales + pocos_ejemplos
    ]
    embeddings = cargar_o_generar_embeddings(textos) if textos else {}
    principales = deduplicar_casi_duplicados(
        principales,
        embeddings,
        eliminados["casi_duplicados"],
    )
    pocos_ejemplos = deduplicar_casi_duplicados(
        pocos_ejemplos,
        embeddings,
        eliminados["casi_duplicados"],
    )
    return eliminados, principales, pocos_ejemplos


def dataframe_de_filas(filas: list[dict[str, Any]], prefijo_id: str) -> pd.DataFrame:
    filas_con_id = []
    for indice, fila in enumerate(filas, start=1):
        fila_con_id = {"id": f"{prefijo_id}{indice:06d}", **fila}
        filas_con_id.append(fila_con_id)
    dataframe = pd.DataFrame(filas_con_id)
    return dataframe.reindex(columns=COLUMNAS_DATASET)


def tabla_conteos(
    conteos: Counter[tuple[str, str]],
) -> list[list[str | int]]:
    return [
        [riesgo, origen, conteos[(riesgo, origen)]]
        for riesgo in RIESGOS
        for origen in ("sintetico", "publico")
        if conteos[(riesgo, origen)]
    ]


def construir_resumen(
    dataframe: pd.DataFrame,
    fewshot_count: int,
    eliminados: dict[str, Counter[tuple[str, str]]],
    numero_grupos: int,
) -> str:
    total = len(dataframe)
    lineas = [
        "# Resumen del dataset consolidado",
        "",
        f"- Total de mensajes en `dataset.csv`: **{total}**.",
        f"- Mensajes reservados en `fewshot_pool.csv`: **{fewshot_count}**.",
        f"- Grupos representados en `dataset.csv`: **{numero_grupos}**.",
        "",
        "## Distribución por etiqueta_riesgo",
        "",
        "| Clase | Cantidad | Porcentaje |",
        "|---|---:|---:|",
    ]
    for riesgo in RIESGOS:
        cantidad = int((dataframe["etiqueta_riesgo"] == riesgo).sum())
        porcentaje = 100 * cantidad / total if total else 0
        lineas.append(f"| {riesgo} | {cantidad} | {porcentaje:.2f}% |")

    lineas.extend(
        [
            "",
            "## Distribución por origen",
            "",
            "| Origen | Cantidad | Porcentaje |",
            "|---|---:|---:|",
        ]
    )
    for origen, cantidad in dataframe["origen"].value_counts().items():
        porcentaje = 100 * int(cantidad) / total if total else 0
        lineas.append(f"| {origen} | {int(cantidad)} | {porcentaje:.2f}% |")

    lineas.extend(
        [
            "",
            "## Frecuencia de técnicas",
            "",
            "| Técnica | Mensajes positivos |",
            "|---|---:|",
        ]
    )
    for tecnica in TECNICAS:
        lineas.append(
            f"| {tecnica} | {int(dataframe[tecnica].astype(bool).sum())} |"
        )

    lineas.extend(
        [
            "",
            "## Distribución por tipo_fraude",
            "",
            "| Tipo | Cantidad |",
            "|---|---:|",
        ]
    )
    tipos = dataframe["tipo_fraude"].fillna("sin_tipo_fraude").value_counts()
    for tipo, cantidad in tipos.items():
        lineas.append(f"| {tipo} | {int(cantidad)} |")

    lineas.extend(
        [
            "",
            "## Eliminaciones por filtro, clase y origen",
            "",
        ]
    )
    for nombre, conteos in eliminados.items():
        lineas.extend(
            [
                f"### {nombre.replace('_', ' ').capitalize()}",
                "",
                "| Clase | Origen | Eliminados |",
                "|---|---|---:|",
            ]
        )
        filas_conteo = tabla_conteos(conteos)
        if filas_conteo:
            lineas.extend(
                f"| {riesgo} | {origen} | {cantidad} |"
                for riesgo, origen, cantidad in filas_conteo
            )
        else:
            lineas.append("| — | — | 0 |")
        lineas.append("")

    return "\n".join(lineas).rstrip() + "\n"


def main() -> None:
    registros, conteos_vacios = cargar_registros()
    eliminados, principales, pocos_ejemplos = contar_eliminados_por_filtro(
        registros,
        conteos_vacios,
    )

    for indice, fila in enumerate(principales, start=1):
        fila["id"] = indice
    for indice, fila in enumerate(pocos_ejemplos, start=1):
        fila["id"] = f"fs_{indice:06d}"

    dataframe = pd.DataFrame(principales).reindex(columns=COLUMNAS_DATASET)
    dataframe_fewshot = pd.DataFrame(pocos_ejemplos).reindex(
        columns=COLUMNAS_DATASET
    )

    ruta_dataset = DATA_DIR / "processed" / "dataset.csv"
    ruta_fewshot = DATA_DIR / "processed" / "fewshot_pool.csv"
    ruta_resumen = PROJECT_ROOT / "results" / "resumen_dataset.md"
    for ruta in (ruta_dataset, ruta_fewshot, ruta_resumen):
        ruta.parent.mkdir(parents=True, exist_ok=True)

    dataframe.to_csv(ruta_dataset, index=False, encoding="utf-8")
    dataframe_fewshot.to_csv(ruta_fewshot, index=False, encoding="utf-8")
    resumen = construir_resumen(
        dataframe,
        len(dataframe_fewshot),
        eliminados,
        int(dataframe["grupo"].nunique()) if not dataframe.empty else 0,
    )
    ruta_resumen.write_text(resumen, encoding="utf-8")

    print(f"Dataset: {ruta_dataset} ({len(dataframe)} mensajes).")
    print(f"Pool few-shot: {ruta_fewshot} ({len(dataframe_fewshot)} mensajes).")
    print(f"Resumen: {ruta_resumen}")
    for nombre, conteos in eliminados.items():
        print(f"Eliminados por {nombre}: {sum(conteos.values())}.")


if __name__ == "__main__":
    main()
