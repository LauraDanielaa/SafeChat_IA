"""Validacion, anonimización y extracción de señales de mensajes."""

import re
import unicodedata

from .config import DATA_DIR, MAX_CHARS

RE_TEL = re.compile(r"(?<!\d)(?:\+?57\s?)?3\d{2}[\s-]?\d{3}[\s-]?\d{4}(?!\d)")
RE_CTA = re.compile(r"(?<!\d)\d{8,16}(?!\d)")
RE_URL = re.compile(
    r"(?i)\b(?:https?://|www\.)?[a-z0-9]"
    r"(?:[a-z0-9-]*[a-z0-9])?\.[a-z]{2,}"
    r"(?::\d+)?(?:/[^\s<>]*)?"
)
RE_CODIGO = re.compile(r"\b(?:codigo|codigos|clave|claves)\b")
RE_DINERO = re.compile(
    r"\b(?:dinero|plata|transferencia|transferir|consignar|consignacion|"
    r"prestame|prestamo|giro|recarga|pagar|paga|pago|cuota)\b"
)
RE_CAMBIO = re.compile(
    r"\b(?:cambie|cambio|cambiar)\s+de\s+numero\b"
    r"|\bnumero\s+nuevo\b"
    r"|\bnuevo\s+numero\b"
    r"|\bestrene\s+numero\b"
)

URGENCIA = [
    "codigo de verificacion",
    "codigo que te llego",
    "nequi",
    "daviplata",
    "transferencia",
    "consignar",
    "prestame",
    "numero nuevo",
    "cambie de numero",
    "urgente",
    "hoy mismo",
    "bloqueada",
    "bloqueado",
    "ultimo aviso",
    "inmediatamente",
    "ahora mismo",
    "en este momento",
    "por favor rapido",
    "antes de que",
    "se vence",
    "vence hoy",
    "ultima oportunidad",
    "ultimos minutos",
    "ya mismo",
    "no cuelgues",
    "es una emergencia",
    "me urge",
]

COLS_VAR = [
    "contiene_url",
    "url_es_acortada",
    "n_exclamaciones",
    "n_urgencia",
    "pide_codigo",
    "menciona_dinero",
    "cambio_numero",
    "longitud",
]

_RE_URL_ACORTADA = re.compile(
    r"(?i)(?<![\w.-])(?:bit\.ly|tinyurl\.com|cutt\.ly|t\.co|is\.gd|rebrand\.ly)"
    r"(?![\w.-])"
)
_RE_URGENCIA = re.compile(
    r"\b(?:"
    + "|".join(re.escape(termino) for termino in sorted(URGENCIA, key=len, reverse=True))
    + r")\b"
)


def _sin_tildes(texto: str) -> str:
    return "".join(
        caracter
        for caracter in unicodedata.normalize("NFKD", texto.casefold())
        if not unicodedata.combining(caracter)
    )


def _nombres_comunes() -> list[str]:
    ruta = DATA_DIR / "nombres.txt"
    return [
        _sin_tildes(nombre.strip())
        for nombre in ruta.read_text(encoding="utf-8").splitlines()
        if nombre.strip()
    ]


_NOMBRES = sorted(set(_nombres_comunes()), key=len, reverse=True)
_RE_NOMBRES = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(nombre) for nombre in _NOMBRES) + r")(?!\w)",
    re.IGNORECASE,
)


def validar_entrada(texto: str) -> None:
    """Rechaza mensajes vacíos o que exceden el límite configurado."""
    if not isinstance(texto, str) or not texto.strip():
        raise ValueError("El mensaje no puede estar vacío.")
    if len(texto) > MAX_CHARS:
        raise ValueError(f"El mensaje supera el máximo de {MAX_CHARS} caracteres.")


def anonimizar(texto: str) -> str:
    """Enmascara teléfonos, cuentas y nombres sin alterar las URL."""
    texto = RE_TEL.sub("<TEL>", texto)
    texto = RE_CTA.sub("<CUENTA>", texto)

    texto_normalizado = _sin_tildes(texto)
    indices_originales = []
    for indice, caracter in enumerate(texto):
        representacion = _sin_tildes(caracter)
        indices_originales.extend([indice] * len(representacion))

    rangos_url = [coincidencia.span() for coincidencia in RE_URL.finditer(texto)]
    coincidencias = []
    for coincidencia in _RE_NOMBRES.finditer(texto_normalizado):
        inicio = indices_originales[coincidencia.start()]
        fin = indices_originales[coincidencia.end() - 1] + 1
        if not any(inicio < fin_url and fin > inicio_url for inicio_url, fin_url in rangos_url):
            coincidencias.append((inicio, fin))
    for inicio, fin in reversed(coincidencias):
        texto = texto[:inicio] + "<NOMBRE>" + texto[fin:]
    return texto


def normalizar(texto: str) -> str:
    """Convierte a minúsculas sin tildes y colapsa espacios."""
    return re.sub(r"\s+", " ", _sin_tildes(texto)).strip()


def extraer_variables(texto_anon: str) -> dict[str, bool | int]:
    """Extrae señales de riesgo aplicando expresiones sobre texto normalizado."""
    texto_norm = normalizar(texto_anon)
    urls = list(RE_URL.finditer(texto_norm))
    return {
        "contiene_url": bool(urls),
        "url_es_acortada": any(
            _RE_URL_ACORTADA.search(url.group(0)) for url in urls
        ),
        "n_exclamaciones": texto_norm.count("!") + texto_norm.count("¡"),
        "n_urgencia": sum(1 for _ in _RE_URGENCIA.finditer(texto_norm)),
        "pide_codigo": bool(RE_CODIGO.search(texto_norm)),
        "menciona_dinero": bool(RE_DINERO.search(texto_norm)),
        "cambio_numero": bool(RE_CAMBIO.search(texto_norm)),
        "longitud": len(texto_norm),
    }


def preprocesar(texto: str) -> tuple[str, str, dict[str, bool | int]]:
    """Valida y produce el texto anonimizado, normalizado y sus variables."""
    validar_entrada(texto)
    texto_anon = anonimizar(texto)
    texto_norm = normalizar(texto_anon)
    return texto_anon, texto_norm, extraer_variables(texto_anon)
