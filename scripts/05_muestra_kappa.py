"""Crea una muestra estratificada para doble anotación o calcula Cohen kappa."""

import argparse
import math
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import load_workbook
from sklearn.metrics import cohen_kappa_score

from safechat.config import DATA_DIR, PROJECT_ROOT, RIESGOS

FRACCION_MUESTRA = 0.10
SEMILLA = 42
HOJA_ANOTACION = "Anotacion"
HOJA_REFERENCIA = "Referencia"
NOMBRE_COLUMNA = "etiqueta_anotador2"


def cuotas_estratificadas(
    disponibles: dict[str, int],
    objetivo: int,
) -> dict[str, int]:
    total = sum(disponibles.values())
    if total == 0 or objetivo == 0:
        return {riesgo: 0 for riesgo in RIESGOS}

    objetivo = min(objetivo, total)
    proporciones = {
        riesgo: objetivo * disponibles.get(riesgo, 0) / total
        for riesgo in RIESGOS
    }
    cuotas = {
        riesgo: min(disponibles.get(riesgo, 0), math.floor(proporciones[riesgo]))
        for riesgo in RIESGOS
    }
    faltantes = objetivo - sum(cuotas.values())
    orden = sorted(
        RIESGOS,
        key=lambda riesgo: proporciones[riesgo] - math.floor(proporciones[riesgo]),
        reverse=True,
    )
    while faltantes:
        progreso = False
        for riesgo in orden:
            if cuotas[riesgo] < disponibles.get(riesgo, 0):
                cuotas[riesgo] += 1
                faltantes -= 1
                progreso = True
                if faltantes == 0:
                    break
        if not progreso:
            break
    return cuotas


def crear_muestra(dataframe: pd.DataFrame) -> pd.DataFrame:
    if "origen" not in dataframe or "etiqueta_riesgo" not in dataframe:
        raise ValueError("dataset.csv debe incluir origen y etiqueta_riesgo.")

    total = len(dataframe)
    publicos = dataframe.loc[dataframe["origen"].eq("publico")]
    no_publicos = dataframe.loc[~dataframe["origen"].eq("publico")]
    objetivo = max(math.ceil(total * FRACCION_MUESTRA), len(publicos))
    cantidad_adicional = min(objetivo - len(publicos), len(no_publicos))
    disponibles = {
        riesgo: int(no_publicos["etiqueta_riesgo"].eq(riesgo).sum())
        for riesgo in RIESGOS
    }
    cuotas = cuotas_estratificadas(disponibles, cantidad_adicional)

    seleccionados = [publicos]
    for riesgo, cantidad in cuotas.items():
        if cantidad == 0:
            continue
        estrato = no_publicos.loc[
            no_publicos["etiqueta_riesgo"].eq(riesgo)
        ]
        seleccionados.append(
            estrato.sample(n=cantidad, random_state=SEMILLA)
        )

    muestra = pd.concat(seleccionados, ignore_index=True)
    if len(muestra):
        muestra = muestra.sample(frac=1, random_state=SEMILLA).reset_index(drop=True)
    return muestra


def crear_archivo_xlsx(dataframe: pd.DataFrame, destino: Path) -> int:
    muestra = crear_muestra(dataframe)
    hoja_anotacion = muestra.loc[:, ["id", "texto_anon"]].copy()
    hoja_anotacion[NOMBRE_COLUMNA] = ""
    hoja_referencia = muestra.loc[:, ["id", "etiqueta_riesgo"]].copy()

    destino.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(destino, engine="openpyxl") as writer:
        hoja_anotacion.to_excel(
            writer,
            sheet_name=HOJA_ANOTACION,
            index=False,
        )
        hoja_referencia.to_excel(
            writer,
            sheet_name=HOJA_REFERENCIA,
            index=False,
        )
    libro = load_workbook(destino)
    libro[HOJA_REFERENCIA].sheet_state = "hidden"
    libro.save(destino)
    return len(muestra)


def calcular_kappa(archivo: Path, destino: Path) -> float:
    if not archivo.exists():
        raise FileNotFoundError(f"No existe la hoja de anotación: {archivo}")

    libro = load_workbook(archivo, data_only=True)
    if HOJA_ANOTACION not in libro.sheetnames or HOJA_REFERENCIA not in libro.sheetnames:
        raise ValueError("El libro debe tener las hojas Anotacion y Referencia.")
    hoja_anotacion = libro[HOJA_ANOTACION]
    hoja_referencia = libro[HOJA_REFERENCIA]

    encabezados_anotacion = {
        celda.value: celda.column for celda in hoja_anotacion[1]
    }
    encabezados_referencia = {
        celda.value: celda.column for celda in hoja_referencia[1]
    }
    requeridos_anotacion = {"id", NOMBRE_COLUMNA}
    if not requeridos_anotacion.issubset(encabezados_anotacion):
        raise ValueError("Faltan id o etiqueta_anotador2 en la hoja Anotacion.")
    if not {"id", "etiqueta_riesgo"}.issubset(encabezados_referencia):
        raise ValueError("Faltan id o etiqueta_riesgo en la hoja Referencia.")

    columna_id = encabezados_anotacion["id"]
    columna_anotador2 = encabezados_anotacion[NOMBRE_COLUMNA]
    etiqueta_por_id: dict[Any, str] = {}
    for fila in range(2, hoja_referencia.max_row + 1):
        identificador = hoja_referencia.cell(
            fila,
            encabezados_referencia["id"],
        ).value
        etiqueta = hoja_referencia.cell(
            fila,
            encabezados_referencia["etiqueta_riesgo"],
        ).value
        etiqueta_por_id[identificador] = etiqueta

    etiquetas_originales: list[str] = []
    etiquetas_anotador2: list[str] = []
    for fila in range(2, hoja_anotacion.max_row + 1):
        identificador = hoja_anotacion.cell(fila, columna_id).value
        anotacion = hoja_anotacion.cell(fila, columna_anotador2).value
        if anotacion is None or not str(anotacion).strip():
            raise ValueError(
                f"Falta etiqueta_anotador2 en la fila {fila}; no se calcula kappa."
            )
        etiqueta_original = etiqueta_por_id.get(identificador)
        if etiqueta_original not in RIESGOS or anotacion not in RIESGOS:
            raise ValueError(
                f"Etiquetas no permitidas en la fila {fila}; use {RIESGOS}."
            )
        etiquetas_originales.append(etiqueta_original)
        etiquetas_anotador2.append(anotacion)

    kappa = float(cohen_kappa_score(etiquetas_originales, etiquetas_anotador2))
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(
        "# Acuerdo de doble anotación\n\n"
        f"- Mensajes anotados: **{len(etiquetas_originales)}**.\n"
        f"- Kappa de Cohen: **{kappa:.4f}**.\n",
        encoding="utf-8",
    )
    return kappa


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--calcular",
        action="store_true",
        help="calcula Cohen kappa si la segunda columna está completa.",
    )
    argumentos = parser.parse_args()
    ruta_excel = PROJECT_ROOT / "results" / "etiquetado_doble.xlsx"

    if argumentos.calcular:
        kappa = calcular_kappa(
            ruta_excel,
            PROJECT_ROOT / "results" / "kappa.md",
        )
        print(f"Kappa de Cohen: {kappa:.4f}")
        return

    ruta_dataset = DATA_DIR / "processed" / "dataset.csv"
    dataframe = pd.read_csv(ruta_dataset)
    cantidad = crear_archivo_xlsx(dataframe, ruta_excel)
    total_publicos = int(dataframe["origen"].eq("publico").sum())
    print(
        f"Muestra guardada: {ruta_excel} ({cantidad} mensajes; "
        f"{total_publicos} públicos incluidos)."
    )


if __name__ == "__main__":
    main()
