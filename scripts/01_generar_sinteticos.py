"""Genera lotes etiquetados de mensajes sintéticos mediante LLMClient."""

import argparse
import itertools
import json
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from safechat.config import DATA_DIR, RIESGOS, TECNICAS
from safechat.llm_client import LLMClient

MENSAJES_POR_LOTE = 20
ESTILOS = (
    "informal_con_errores",
    "formal",
    "con_emojis",
    "abreviado",
)
TIPOS_FRAUDE = (
    "familiar_cambio_numero",
    "banco_bloqueo",
    "paquete_retenido",
    "premio_sorteo",
    "oferta_empleo",
    "codigo_whatsapp",
    "prestamo_falso",
    "inversion",
)
DESCRIPCION_ESTILOS = {
    "informal_con_errores": "Informal, con errores naturales ocasionales.",
    "formal": "Formal y bien puntuado, sin sonar como plantilla.",
    "con_emojis": "Conversacional y con emojis usados naturalmente.",
    "abreviado": "Abreviaturas comunes de WhatsApp, legible y natural.",
}
TEMAS_LEGITIMOS_POR_CATEGORIA = {
    "trabajo": (
        "coordinar un cambio de turno con el equipo",
        "avisar que ya se envió un informe solicitado",
        "pedir ayuda con una hoja de cálculo del trabajo",
        "confirmar la hora de una reunión del equipo",
        "solicitar una silla o elemento para el puesto de trabajo",
        "organizar el almuerzo entre compañeros de oficina",
        "felicitar a una compañera por un ascenso",
    ),
    "universidad": (
        "armar un grupo de estudio para un parcial",
        "recordar la fecha de entrega de un trabajo en grupo",
        "avisar que cambiaron el salón de una clase",
        "preguntar por un libro prestado en la biblioteca",
        "contar que el profesor canceló la clase de hoy",
        "coordinar la asistencia a una ceremonia de grado",
        "resolver una duda sobre la matrícula del semestre",
    ),
    "salud y citas médicas": (
        "confirmar una cita médica previamente agendada",
        "coordinar una cita odontológica de rutina",
        "avisar que ya se puede recoger una fórmula médica",
        "cambiar la hora de un examen de laboratorio",
        "preguntar cómo sigue un familiar después de una consulta",
        "recordar una jornada de vacunación del barrio",
        "consultar los ejercicios indicados en fisioterapia",
    ),
    "compras y domicilios": (
        "organizar la lista para el mercado de la semana",
        "avisar que llegó un domicilio que ya habían pedido",
        "coordinar la devolución de una prenda con su recibo",
        "preguntar qué ingredientes faltan para cocinar",
        "consultar por el retraso de una silla comprada",
        "acordar quién recoge una compra hecha entre varios",
        "compartir el comprobante de una garantía de compra",
    ),
    "transporte": (
        "preguntar por el horario habitual de una ruta de bus",
        "coordinar un viaje compartido al trabajo",
        "avisar que el taxi ya llegó al punto acordado",
        "llevar la bicicleta al taller para un mantenimiento",
        "comentar un cierre vial anunciado en la radio",
        "organizar el uso de un parqueadero entre familiares",
        "acordar quién recoge a alguien en el aeropuerto",
    ),
    "servicios públicos": (
        "avisar de una revisión programada del medidor de agua",
        "recordar consultar la factura de luz en la aplicación oficial",
        "coordinar una visita técnica de gas ya solicitada",
        "informar el horario de mantenimiento del acueducto",
        "recordar el día de recolección de reciclaje del sector",
        "comentar una interrupción de internet reportada al proveedor",
        "revisar en familia el consumo de agua del último recibo",
    ),
    "trámites": (
        "coordinar una cita para renovar un documento de identidad",
        "recordar una cita de declaración de impuestos",
        "consultar qué llevar a una cita de la EPS",
        "pedir un certificado laboral por el canal habitual",
        "actualizar la dirección en un portal conocido",
        "revisar los documentos para una matrícula escolar",
        "renovar el carné de una biblioteca municipal",
    ),
    "vecinos y conjunto": (
        "coordinar el horario de mantenimiento del ascensor",
        "recordar la reunión mensual de la copropiedad",
        "preguntar por un paquete entregado en portería",
        "organizar la limpieza de una zona compartida",
        "avisar que encontraron unas llaves en el pasillo",
        "conversar sobre el horario de una reparación ruidosa",
    ),
    "deportes": (
        "confirmar el entrenamiento de fútbol del barrio",
        "coordinar la hora de un partido amistoso",
        "invitar a caminar por el parque el fin de semana",
        "inscribirse juntos a una carrera recreativa",
        "avisar el cambio de horario de una clase de gimnasio",
        "organizar el transporte a un torneo infantil",
        "comentar el resultado de un partido local",
    ),
    "mascotas": (
        "confirmar el control veterinario de una mascota",
        "coordinar quién saca a pasear al perro",
        "encargar el alimento habitual de un gato",
        "compartir que apareció un gato perdido en el conjunto",
        "cambiar la hora de una clase de obediencia canina",
    ),
    "planes familiares": (
        "organizar un pícnic familiar en un parque",
        "coordinar el almuerzo dominical en casa de la abuela",
        "invitar a la familia a un asado planeado para el sábado",
        "proponer una noche de juegos de mesa en casa",
        "repartir tareas para una celebración de cumpleaños",
        "organizar una visita familiar a un pueblo cercano",
        "coordinar una cena para celebrar una fecha especial",
        "llevar a los niños a un museo durante las vacaciones",
    ),
}
TEMAS_LEGITIMOS = tuple(
    f"{categoria}: {tema}"
    for categoria, temas in TEMAS_LEGITIMOS_POR_CATEGORIA.items()
    for tema in temas
)


@dataclass(frozen=True)
class Lote:
    grupo: str
    etiqueta_riesgo: str
    tecnicas: tuple[str, ...]
    tipo_fraude: str | None
    estilo_redaccion: str
    enfoque: str
    tema: str | None = None


class LimitadorSolicitudes:
    """Aplica LLM_RPM a cada llamada, también con proveedores sin limitador propio."""

    def __init__(self, solicitudes_por_minuto: int) -> None:
        self._limite = solicitudes_por_minuto
        self._marcas: deque[float] = deque()
        self._lock = Lock()

    def esperar_turno(self) -> None:
        with self._lock:
            while True:
                ahora = time.monotonic()
                while self._marcas and ahora - self._marcas[0] >= 60:
                    self._marcas.popleft()
                if len(self._marcas) < self._limite:
                    self._marcas.append(ahora)
                    return
                time.sleep(self._marcas[0] + 60 - ahora)


class LoteInvalidoError(ValueError):
    """La respuesta no cumple el formato de mensajes requerido para un lote."""


def crear_lotes() -> list[Lote]:
    lotes: list[Lote] = []
    contador = 0

    for indice in range(75):
        contador += 1
        lotes.append(
            Lote(
                grupo=f"sint_{contador:03d}",
                etiqueta_riesgo="legitimo",
                tecnicas=(),
                tipo_fraude=None,
                estilo_redaccion=ESTILOS[indice % len(ESTILOS)],
                enfoque="Conversación cotidiana genuina, sin técnica ni patrón de fraude.",
                tema=TEMAS_LEGITIMOS[indice],
            )
        )

    for indice in range(20):
        contador += 1
        tecnica = TECNICAS[indice % len(TECNICAS)]
        tipo = TIPOS_FRAUDE[indice % len(TIPOS_FRAUDE)]
        lotes.append(
            Lote(
                grupo=f"sint_{contador:03d}",
                etiqueta_riesgo="sospechoso",
                tecnicas=(tecnica,),
                tipo_fraude=tipo,
                estilo_redaccion=ESTILOS[indice % len(ESTILOS)],
                enfoque=(
                    "Mostrar únicamente esta señal aislada o ambigua; "
                    "no pedir dinero, códigos, claves, credenciales ni datos personales."
                ),
            )
        )

    pares = list(itertools.combinations(TECNICAS, 2))
    combinaciones_fraudulentas = pares + [
        (TECNICAS[0], TECNICAS[1], TECNICAS[2]),
        (TECNICAS[1], TECNICAS[3], TECNICAS[4]),
        (TECNICAS[0], TECNICAS[4], TECNICAS[5]),
        (TECNICAS[2], TECNICAS[5], TECNICAS[6]),
    ]
    for indice in range(25):
        contador += 1
        lotes.append(
            Lote(
                grupo=f"sint_{contador:03d}",
                etiqueta_riesgo="fraudulento",
                tecnicas=combinaciones_fraudulentas[indice],
                tipo_fraude=TIPOS_FRAUDE[indice % len(TIPOS_FRAUDE)],
                estilo_redaccion=ESTILOS[indice % len(ESTILOS)],
                enfoque=(
                    "Combinar las señales indicadas o solicitar dinero, códigos "
                    "o datos sensibles bajo presión."
                ),
            )
        )

    lotes.extend(
        [
            Lote(
                "fewshot_legitimo",
                "legitimo",
                (),
                None,
                "informal_con_errores",
                "Conversación cotidiana genuina, sin técnica ni patrón de fraude.",
            ),
            Lote(
                "fewshot_sospechoso",
                "sospechoso",
                ("urgencia",),
                "banco_bloqueo",
                "formal",
                "Una sola señal ambigua, sin pedir dinero, códigos, claves ni credenciales.",
            ),
            Lote(
                "fewshot_fraudulento",
                "fraudulento",
                ("suplantacion", "urgencia", "info_sensible"),
                "codigo_whatsapp",
                "abreviado",
                "Suplantación con presión y solicitud de un código de verificación.",
            ),
            Lote(
                "fewshot_sospechoso_enlace",
                "sospechoso",
                ("enlace",),
                "enlace_sospechoso",
                "formal",
                (
                    "Una sola señal ambigua: mencionar un enlace acortado o de "
                    "dominio inusual, sin pedir dinero, códigos, claves, "
                    "credenciales ni datos personales. No incluyas URLs visitables; "
                    "usa el dominio reservado .example."
                ),
            ),
            Lote(
                "fewshot_sospechoso_cambio_canal",
                "sospechoso",
                ("cambio_canal",),
                "cambio_numero_sospechoso",
                "informal_con_errores",
                (
                    "Una sola señal ambigua: avisar de un nuevo número e invitar "
                    "a continuar la conversación por ese canal, sin pedir dinero, "
                    "códigos, claves, credenciales ni datos personales."
                ),
            ),
            Lote(
                "fewshot_fraudulento_emocional_dinero",
                "fraudulento",
                ("emocional", "dinero"),
                "prestamo_falso",
                "con_emojis",
                (
                    "Combinar una apelación emocional con una solicitud inesperada "
                    "de dinero bajo presión. No incluir enlaces, cambio de canal, "
                    "códigos, claves, credenciales ni datos personales."
                ),
            ),
        ]
    )
    return lotes


def construir_prompt(lote: Lote) -> str:
    tecnicas = ", ".join(lote.tecnicas) if lote.tecnicas else "ninguna"
    tipo = lote.tipo_fraude or "ninguno (conversación genuina)"
    tema = f"Tema único del lote: {lote.tema}\n" if lote.tema else ""
    reglas_estilo = (
        "Usa errores comunes de chat solo en este estilo: omitir tildes o usar "
        "«q» y «xq» de forma natural."
        if lote.estilo_redaccion == "informal_con_errores"
        else "Escribe con ortografía cuidada; no introduzcas errores intencionales."
    )
    return (
        "Genera exactamente 20 mensajes distintos que parezcan mensajes reales de "
        "WhatsApp en español colombiano. Varía situaciones, vocabulario y "
        "construcción; no repitas plantillas ni empieces todos igual. No reutilices "
        "la misma jerga, muletilla o vocativo en varios mensajes del lote. Cada "
        "mensaje debe tener entre 5 y 60 palabras. No incluyas explicaciones, "
        "etiquetas ni numeración dentro de los textos.\n\n"
        f"Clase fija del lote: {lote.etiqueta_riesgo}.\n"
        f"Técnicas fijadas para todo el lote: {tecnicas}.\n"
        f"Tipo de fraude fijado para todo el lote: {tipo}.\n"
        f"Estilo de redacción: {DESCRIPCION_ESTILOS[lote.estilo_redaccion]}\n"
        f"{reglas_estilo}\n"
        f"{tema}"
        f"Enfoque: {lote.enfoque}\n\n"
        "Mantén todos los mensajes coherentes con esa clase y esas señales. Para "
        "legítimos incluye también casos difíciles genuinos: familiares que piden "
        "dinero por una razón real, avisos bancarios sin enlaces, recordatorios de "
        "citas y usos normales de «urgente». Para sospechosos usa solo la señal "
        "indicada y no pidas dinero, códigos, claves, credenciales ni datos "
        "personales. Para fraudulentos refleja las señales indicadas sin usar "
        "datos reales, URLs funcionales, teléfonos ni cuentas reales.\n\n"
        'Devuelve únicamente un objeto JSON con esta forma: {"mensajes": '
        '["texto 1", "texto 2", ...]}. La lista debe contener exactamente 20 '
        "cadenas no vacías."
    )


def validar_respuesta(respuesta: dict[str, object]) -> list[str]:
    mensajes = respuesta.get("mensajes")
    if not isinstance(mensajes, list) or len(mensajes) != MENSAJES_POR_LOTE:
        raise LoteInvalidoError(
            f"se esperaban {MENSAJES_POR_LOTE} mensajes en la lista 'mensajes'."
        )
    if any(not isinstance(mensaje, str) or not mensaje.strip() for mensaje in mensajes):
        raise LoteInvalidoError("la lista contiene mensajes vacíos o no textuales.")
    mensajes_limpios = [mensaje.strip() for mensaje in mensajes]
    if any(not 5 <= len(mensaje.split()) <= 60 for mensaje in mensajes_limpios):
        raise LoteInvalidoError("cada mensaje debe tener entre 5 y 60 palabras.")
    if len({mensaje.casefold() for mensaje in mensajes_limpios}) != len(mensajes_limpios):
        raise LoteInvalidoError("la lista contiene mensajes duplicados.")
    return mensajes_limpios


def etiquetar_mensajes(lote: Lote, mensajes: list[str]) -> list[dict[str, object]]:
    return [
        {
            "grupo": lote.grupo,
            "texto": texto,
            "etiqueta_riesgo": lote.etiqueta_riesgo,
            **{tecnica: tecnica in lote.tecnicas for tecnica in TECNICAS},
            "tipo_fraude": lote.tipo_fraude,
            "estilo_redaccion": lote.estilo_redaccion,
            "tema": lote.tema,
            "origen": "sintetico",
        }
        for texto in mensajes
    ]


def ruta_lote(lote: Lote) -> Path:
    return DATA_DIR / "interim" / "sinteticos" / f"{lote.grupo}.json"


def guardar_lote(ruta: Path, registros: list[dict[str, object]]) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta.with_suffix(".tmp")
    try:
        temporal.write_text(
            json.dumps(registros, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporal.replace(ruta)
    finally:
        if temporal.exists():
            temporal.unlink()


def generar_lote(
    cliente: LLMClient,
    limitador: LimitadorSolicitudes,
    lote: Lote,
) -> tuple[list[dict[str, object]], bool]:
    ruta = ruta_lote(lote)
    if ruta.exists():
        return json.loads(ruta.read_text(encoding="utf-8")), False

    ultimo_error: ValueError | None = None
    for intento in range(2):
        limitador.esperar_turno()
        try:
            respuesta = cliente.chat_json(
                system=(
                    "Eres un generador de datos sintéticos para una investigación "
                    "defensiva de detección de fraude. Sigue la especificación del "
                    "lote y devuelve solo el JSON solicitado."
                ),
                messages=[{"role": "user", "content": construir_prompt(lote)}],
            )
            mensajes = validar_respuesta(respuesta)
        except ValueError as error:
            ultimo_error = error
            print(
                f"  Respuesta inválida en intento {intento + 1}/2 "
                f"para {lote.grupo}: {error}"
            )
            continue

        registros = etiquetar_mensajes(lote, mensajes)
        guardar_lote(ruta, registros)
        return registros, True

    if ultimo_error is None:
        raise RuntimeError(f"No se pudo validar el lote {lote.grupo}.")
    raise LoteInvalidoError(
        f"{lote.grupo} falló después de 2 intentos: {ultimo_error}"
    ) from ultimo_error


def mostrar_plan(
    lotes: list[Lote],
    prueba: bool,
    max_lotes: int | None,
    clase: str | None,
) -> None:
    principales = [lote for lote in lotes if not lote.grupo.startswith("fewshot_")]
    reservados = [lote for lote in lotes if lote.grupo.startswith("fewshot_")]
    conteos = {
        riesgo: sum(lote.etiqueta_riesgo == riesgo for lote in principales)
        for riesgo in RIESGOS
    }
    llamadas = len(lotes)
    print("Plan de generación:")
    print(
        f"  principales: {len(principales)} lotes / "
        f"{len(principales) * MENSAJES_POR_LOTE} mensajes "
        f"(legítimos {conteos['legitimo']}, sospechosos "
        f"{conteos['sospechoso']}, fraudulentos {conteos['fraudulento']})"
    )
    print(
        f"  few-shot reservados y separados: {len(reservados)} lotes "
        f"({', '.join(lote.grupo for lote in reservados)})"
    )
    print(
        f"  total: {llamadas} lotes / "
        f"{llamadas * MENSAJES_POR_LOTE} mensajes; "
        f"{llamadas} llamadas base al LLM (hasta {llamadas * 2} con un reintento)."
    )
    if prueba:
        clase_prueba = clase or "legitimo"
        print(f"  ejecución solicitada: 1 lote de prueba de clase {clase_prueba}.")
    elif max_lotes is not None:
        print(f"  ejecución solicitada: máximo {max_lotes} lotes.")


def imprimir_mensajes(registros: list[dict[str, object]]) -> None:
    for indice, registro in enumerate(registros, start=1):
        print(f"{indice:02d}. {registro['texto']}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    opciones = parser.add_mutually_exclusive_group()
    opciones.add_argument(
        "--prueba",
        action="store_true",
        help="genera o carga un lote de 20 mensajes y lo imprime.",
    )
    opciones.add_argument(
        "--max-lotes",
        type=int,
        help="limita la ejecución a los primeros N lotes del plan.",
    )
    opciones.add_argument(
        "--solo-fewshot",
        action="store_true",
        help="genera únicamente los lotes reservados few-shot.",
    )
    parser.add_argument(
        "--clase",
        choices=RIESGOS,
        help="clase del único lote generado con --prueba (por defecto: legitimo).",
    )
    argumentos = parser.parse_args()
    if argumentos.max_lotes is not None and argumentos.max_lotes < 1:
        parser.error("--max-lotes debe ser al menos 1.")
    if argumentos.clase is not None and not argumentos.prueba:
        parser.error("--clase solo se puede usar junto con --prueba.")

    lotes = crear_lotes()
    clase_prueba = argumentos.clase or "legitimo"
    mostrar_plan(lotes, argumentos.prueba, argumentos.max_lotes, clase_prueba)
    if argumentos.prueba:
        seleccion = [
            next(lote for lote in lotes if lote.etiqueta_riesgo == clase_prueba)
        ]
    elif argumentos.solo_fewshot:
        seleccion = [lote for lote in lotes if lote.grupo.startswith("fewshot_")]
    else:
        seleccion = lotes
    if argumentos.max_lotes is not None:
        seleccion = seleccion[:argumentos.max_lotes]

    cliente = LLMClient()
    try:
        solicitudes_por_minuto = int(os.getenv("LLM_RPM", "10"))
    except ValueError as error:
        raise ValueError("LLM_RPM debe ser un entero positivo.") from error
    if solicitudes_por_minuto < 1:
        raise ValueError("LLM_RPM debe ser un entero positivo.")
    limitador = LimitadorSolicitudes(solicitudes_por_minuto)

    fallidos: list[str] = []
    for lote in seleccion:
        print(f"Procesando {lote.grupo} ({lote.etiqueta_riesgo})...")
        try:
            registros, generado = generar_lote(cliente, limitador, lote)
        except LoteInvalidoError as error:
            fallidos.append(lote.grupo)
            print(f"  Lote fallido: {error}")
            continue
        print(
            f"  {'Generado y guardado' if generado else 'Ya existía; omitido'}: "
            f"{ruta_lote(lote)}"
        )
        if argumentos.prueba:
            print(
                f"  Técnicas: {', '.join(lote.tecnicas) or 'ninguna'}; "
                f"tipo de fraude: {lote.tipo_fraude or 'ninguno'}"
            )
            imprimir_mensajes(registros)

    if fallidos:
        print(f"Lotes fallidos ({len(fallidos)}): {', '.join(fallidos)}")


if __name__ == "__main__":
    main()
