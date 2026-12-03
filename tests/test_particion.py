"""Pruebas de separación entre dev, test y los ejemplos few-shot."""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from safechat.config import RIESGOS, TECNICAS

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def test_grupos_sin_interseccion_entre_dev_test_y_fewshot():
    dev = pd.read_csv(PROCESSED / "dev.csv")
    test = pd.read_csv(PROCESSED / "test.csv")
    fewshot = json.loads(
        (ROOT / "artifacts" / "prompts" / "fewshot.json").read_text(
            encoding="utf-8"
        )
    )

    grupos_dev = set(dev["grupo"].astype(str))
    grupos_test = set(test["grupo"].astype(str))
    grupos_fewshot = {ejemplo["grupo"] for ejemplo in fewshot}

    assert grupos_dev.isdisjoint(grupos_test)
    assert grupos_dev.isdisjoint(grupos_fewshot)
    assert grupos_test.isdisjoint(grupos_fewshot)


def test_test_externo_tiene_entre_15_y_25_por_ciento_del_dataset():
    total = len(pd.read_csv(PROCESSED / "dataset.csv"))
    cantidad_test = len(pd.read_csv(PROCESSED / "test.csv"))

    assert 0.15 <= cantidad_test / total <= 0.25


def test_fewshot_tiene_cuatro_por_riesgo_cubre_tecnicas_y_evidencias():
    fewshot = json.loads(
        (ROOT / "artifacts" / "prompts" / "fewshot.json").read_text(
            encoding="utf-8"
        )
    )

    assert len(fewshot) == 12
    assert Counter(ejemplo["riesgo"] for ejemplo in fewshot) == {
        riesgo: 4 for riesgo in RIESGOS
    }
    assert {
        tecnica
        for ejemplo in fewshot
        for tecnica in ejemplo["tecnicas"]
    } == set(TECNICAS)
    assert all(
        evidencia in ejemplo["texto_anon"]
        for ejemplo in fewshot
        for evidencia in ejemplo["evidencias"]
    )
