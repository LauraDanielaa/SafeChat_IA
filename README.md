# SafeChat IA

Proyecto local en Python 3.11 para detectar estafas por ingenieria social en
mensajes de WhatsApp en espanol de Colombia. Sigue la metodologia CRISP-DM.

## Preparar el entorno

En Windows, desde la raiz del proyecto:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
Copy-Item .env.example .env
```

Edita `.env` y configura `LLM_API_KEY`, `LLM_MODEL` y `LLM_PROVIDER`.
`LLM_PROVIDER` admite actualmente `anthropic`; las llamadas tienen un timeout
de 30 segundos. No compartas ni subas el archivo `.env`.

Para registrar las versiones exactas instaladas en el entorno:

```powershell
pip freeze > requirements.lock
```

## Estructura

- `src/safechat/`: configuracion y cliente LLM del proyecto.
- `scripts/`: utilidades ejecutables.
- `data/`: datos raw, interim y processed.
- `artifacts/`: artefactos generados localmente.
- `results/`: resultados y metricas.
- `tests/`: pruebas.
- `docs/`: documentacion.

Verificacion inicial (realiza una llamada al proveedor configurado):

```powershell
python scripts/00_check_env.py
```
