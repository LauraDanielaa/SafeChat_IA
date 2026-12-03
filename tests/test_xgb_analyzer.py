"""Pruebas del contrato y la verificación de integridad del backend XGBoost."""

import hashlib
import json

import joblib
import numpy as np
import pytest
from sklearn.preprocessing import LabelEncoder

from safechat.analizadores import xgb
from safechat.preprocesador import COLS_VAR


class _ModeloRiesgo:
    def predict_proba(self, X):
        return np.asarray([[0.1, 0.7, 0.2]])


class _ModeloTecnicas:
    def predict_proba(self, X):
        return np.asarray([[0.6, 0.4, 0.8, 0.1, 0.2, 0.9, 0.3]])


class _ModeloEmbeddings:
    def encode(self, textos, **kwargs):
        return np.zeros((len(textos), 384), dtype=np.float32)


def _crear_artifacts(directorio):
    ruta_modelo = directorio / "model.joblib"
    joblib.dump(
        {
            "modelo_riesgo": _ModeloRiesgo(),
            "modelo_tecnicas": _ModeloTecnicas(),
            "label_encoder": LabelEncoder().fit(
                ["fraudulento", "legitimo", "sospechoso"]
            ),
        },
        ruta_modelo,
    )
    manifest = {
        "cols_var": COLS_VAR,
        "embedding_model": "paraphrase-multilingual-MiniLM-L12-v2",
        "model_sha256": hashlib.sha256(ruta_modelo.read_bytes()).hexdigest(),
    }
    (directorio / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    return ruta_modelo


def test_hash_alterado_impide_deserializar_modelo(tmp_path, monkeypatch):
    ruta_modelo = _crear_artifacts(tmp_path)
    ruta_modelo.write_bytes(ruta_modelo.read_bytes() + b"alterado")
    monkeypatch.setattr(
        xgb.joblib,
        "load",
        lambda ruta: pytest.fail("joblib.load no debe ejecutarse con hash inválido"),
    )

    with pytest.raises(ValueError, match="SHA-256"):
        xgb.XGBAnalyzer(tmp_path)


def test_clasificar_devuelve_el_contrato_de_cinco_campos(tmp_path, monkeypatch):
    _crear_artifacts(tmp_path)
    monkeypatch.setattr(
        xgb,
        "SentenceTransformer",
        lambda nombre, device: _ModeloEmbeddings(),
    )
    analyzer = xgb.XGBAnalyzer(tmp_path)
    variables = {columna: 0 for columna in COLS_VAR}

    resultado = analyzer.clasificar("Hola, nos vemos mañana", variables)

    assert set(resultado) == {
        "riesgo",
        "tecnicas",
        "tipo_fraude",
        "evidencias",
        "confianza",
    }
    assert resultado == {
        "riesgo": "legitimo",
        "tecnicas": ["suplantacion", "emocional", "cambio_canal"],
        "tipo_fraude": None,
        "evidencias": [],
        "confianza": 0.7,
    }
