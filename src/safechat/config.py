"""Configuracion compartida del proyecto SafeChat IA."""

import os
import random
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

RIESGOS = ["legitimo", "sospechoso", "fraudulento"]
DESCRIPCION_RIESGOS = {
    "legitimo": "Conversacion cotidiana sin tecnica ni patron de fraude.",
    "sospechoso": (
        "Al menos una senal aislada o ambigua, sin peticion directa de dinero, "
        "codigos o credenciales."
    ),
    "fraudulento": (
        "Combina dos o mas tecnicas, o pide dinero, codigos o datos sensibles "
        "bajo presion."
    ),
}

TECNICAS = [
    "suplantacion",
    "urgencia",
    "emocional",
    "info_sensible",
    "dinero",
    "cambio_canal",
    "enlace",
]
DESCRIPCION_TECNICAS = {
    "suplantacion": "Se hace pasar por familiar, banco, empresa o autoridad.",
    "urgencia": "Plazos inmediatos, amenaza de bloqueo o exclamaciones multiples.",
    "emocional": "Miedo, culpa, ayuda a un ser querido, premios o ganancias.",
    "info_sensible": "Pide datos personales, claves o codigos de verificacion.",
    "dinero": "Pide transferencias, recargas o prestamos inesperados.",
    "cambio_canal": "Nuevo numero; invita a continuar en otro canal.",
    "enlace": "URL acortada, dominio extrano o invitacion a grupo.",
}

SEED = 42
MAX_CHARS = int(os.getenv("MAX_CHARS", "2000"))

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"


def set_seeds() -> None:
    """Fija las semillas de los generadores aleatorios usados por el proyecto."""
    random.seed(SEED)
    np.random.seed(SEED)
