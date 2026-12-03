"""Comprueba la configuracion e invoca una vez al proveedor LLM."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from safechat.config import (
    DESCRIPCION_RIESGOS,
    DESCRIPCION_TECNICAS,
    MAX_CHARS,
    RIESGOS,
    SEED,
    TECNICAS,
)
from safechat.llm_client import LLMClient


def main() -> None:
    print(f"RIESGOS (SEED={SEED}, MAX_CHARS={MAX_CHARS}):")
    for riesgo in RIESGOS:
        print(f"- {riesgo}: {DESCRIPCION_RIESGOS[riesgo]}")

    print("TECNICAS:")
    for tecnica in TECNICAS:
        print(f"- {tecnica}: {DESCRIPCION_TECNICAS[tecnica]}")

    respuesta = LLMClient().chat_texto(
        system="Responde solo OK.",
        user="Responde solo OK.",
    )
    print(f"Respuesta del LLM: {respuesta}")


if __name__ == "__main__":
    main()
