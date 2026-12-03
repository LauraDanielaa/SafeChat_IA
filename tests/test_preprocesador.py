"""Pruebas del contrato del preprocesador."""

import pytest

from safechat.preprocesador import (
    COLS_VAR,
    anonimizar,
    extraer_variables,
    normalizar,
    preprocesar,
    validar_entrada,
)


@pytest.mark.parametrize(
    ("mensaje", "telefono"),
    [
        ("Llámame al 300-123-4567", "300-123-4567"),
        ("Llámame al +57 300 123 4567", "+57 300 123 4567"),
    ],
)
def test_anonimiza_telefonos_con_y_sin_codigo_pais(mensaje, telefono):
    assert telefono not in anonimizar(mensaje)
    assert anonimizar(mensaje).endswith("<TEL>")


def test_anonimiza_cuenta_de_diez_digitos():
    assert anonimizar("Cuenta: 1234567890") == "Cuenta: <CUENTA>"


def test_detecta_url_acortada():
    variables = extraer_variables("Revisa https://bit.ly/abc123")

    assert variables["contiene_url"] is True
    assert variables["url_es_acortada"] is True


def test_detecta_cambio_de_numero_con_tildes():
    variables = extraer_variables("Cambié de número, escríbeme por acá")

    assert variables["cambio_numero"] is True


def test_mensaje_legitimo_no_dispara_senales_de_riesgo():
    mensaje_anon, mensaje_norm, variables = preprocesar(
        "Hola, ¿cómo estás? Nos vemos mañana."
    )

    assert mensaje_anon == "Hola, ¿cómo estás? Nos vemos mañana."
    assert mensaje_norm == "hola, ¿como estas? nos vemos manana."
    assert variables["contiene_url"] is False
    assert variables["url_es_acortada"] is False
    assert variables["n_urgencia"] == 0
    assert variables["pide_codigo"] is False
    assert variables["menciona_dinero"] is False
    assert variables["cambio_numero"] is False


def test_normaliza_nombres_sin_enmascarar_senales_utiles():
    assert anonimizar("María usa Nequi y Bancolombia.") == (
        "<NOMBRE> usa Nequi y Bancolombia."
    )
    assert anonimizar("Juanito llamó") == "Juanito llamó"


def test_anonimizar_conserva_url_que_contienen_nombres():
    url = "https://ana.com/carlos"

    assert anonimizar(f"Revisa {url}") == f"Revisa {url}"


def test_normalizar_conserva_emojis_y_signos():
    assert normalizar("¡Qué bien! ¿Vienes? 😊") == "¡que bien! ¿vienes? 😊"


def test_validar_entrada_rechaza_vacio_y_exceso():
    with pytest.raises(ValueError):
        validar_entrada(" \n ")
    with pytest.raises(ValueError):
        validar_entrada("x" * 2001)


def test_columnas_variables_y_longitud():
    variables = extraer_variables("!!! codigo que te llego, por favor")

    assert list(variables) == COLS_VAR
    assert variables["n_exclamaciones"] == 3
    assert variables["n_urgencia"] >= 1
    assert variables["pide_codigo"] is True
    assert variables["longitud"] == len(normalizar("!!! codigo que te llego, por favor"))
