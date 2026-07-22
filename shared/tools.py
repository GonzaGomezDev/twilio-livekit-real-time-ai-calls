"""Herramientas del cerebro compartido (shared/agent_brain.py).

Son funciones sync, sin I/O de red:
  - get_faq_entries()                    -> lee shared/faq.json ("faq"), lo
                                             embebe ENTERO shared/agent_brain.py
                                             en el system prompt (ver ahí el
                                             porqué: evita un round-trip extra).
  - consultar_horario()                  -> abierto/cerrado según shared/faq.json
                                             ("business") + reloj. También se
                                             llama directo desde el system
                                             prompt, NO es una tool de Claude.
  - tomar_mensaje(nombre, telefono, ...) -> loguea un mensaje a logs/messages.jsonl.
                                             Esta SÍ es una tool real (tiene
                                             side effect), corre DENTRO del
                                             loop de tool-use de `stream_reply`.

Toda la info del negocio (nombre, horario, días, timezone, FAQ) vive en
shared/faq.json -- NO en .env/config.py -- para que quien edite el negocio de
la demo toque un solo archivo de datos, no config de infraestructura.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

# Mismo directorio de logs que usa shared/latency.py (<repo>/logs).
_LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
_FAQ_PATH = Path(__file__).resolve().parent / "faq.json"


def _load_data() -> dict[str, Any]:
    """Carga shared/faq.json entero ({"business": {...}, "faq": [...]}).

    Sin cache: es un archivo chico y se puede editar en caliente entre
    llamadas (reiniciar el proceso no es necesario)."""
    if not _FAQ_PATH.exists():
        return {}
    with _FAQ_PATH.open(encoding="utf-8") as fh:
        return json.load(fh)


def get_faq_entries() -> list[dict[str, str]]:
    """Lista cruda de {"question": ..., "answer": ...} del bloque "faq" de
    shared/faq.json. La usa shared/agent_brain.py:system_prompt() para
    embeber TODAS las respuestas directo en el prompt -- no hay tool de
    búsqueda: para un puñado de entradas cortas, es más barato (0 round-trips)
    tenerlas siempre en contexto que hacer que el modelo las pida con una
    herramienta. Si el FAQ creciera mucho (decenas de entradas), reconsiderar
    volver a una tool de búsqueda en vez de embeber todo.
    """
    return _load_data().get("faq", [])


# Defaults si falta el bloque "business" en shared/faq.json (no debería pasar
# en la demo, pero evita un KeyError si alguien lo edita mal).
_BUSINESS_DEFAULTS = {
    "name": "el negocio",
    "hours_open": "09:00",
    "hours_close": "18:00",
    "days": "lunes a viernes",
    "timezone": "America/Argentina/Buenos_Aires",
}


def get_business_info() -> dict[str, str]:
    """Info de identidad/horario del negocio (bloque "business" de
    shared/faq.json): nombre, horario de apertura/cierre, días y timezone.

    La usan consultar_horario() de acá abajo y shared/agent_brain.py (para
    embeber el nombre del negocio directo en el system prompt -- ver el
    comentario ahí sobre por qué el nombre no puede depender de una
    herramienta)."""
    return {**_BUSINESS_DEFAULTS, **_load_data().get("business", {})}


def consultar_horario() -> str:
    """Devuelve si el negocio está abierto ahora y su horario, usando el
    bloque "business" de shared/faq.json (hours_open/close, days, timezone).

    NO es una tool de Claude (no está en TOOLS/_TOOL_FUNCS más abajo):
    shared/agent_brain.py:system_prompt() la llama DIRECTO, en Python, al
    armar el prompt de cada turno, para que el estado abierto/cerrado esté
    siempre disponible sin gastar un round-trip de tool-use en preguntarlo
    (mismo razonamiento que el nombre del negocio). Se recalcula en cada
    turno junto con el resto del prompt, así que sigue siendo el reloj real.

    NOTA: el gating de días es fijo lunes a viernes (weekday 0-4). "days" es
    solo texto informativo para la respuesta; soportar un set de días
    arbitrario queda fuera de este alcance.
    """
    biz = get_business_info()
    now = datetime.now(ZoneInfo(biz["timezone"]))
    is_weekday = now.weekday() < 5  # 0=lunes .. 4=viernes

    open_str = f"{biz['hours_open']} a {biz['hours_close']}"
    if not is_weekday:
        return (
            f"Hoy estamos cerrados. {biz['name']} atiende "
            f"{biz['days']}, de {open_str}."
        )

    current_hm = now.strftime("%H:%M")
    is_open = biz["hours_open"] <= current_hm <= biz["hours_close"]
    estado = "abiertos" if is_open else "cerrados"
    return (
        f"Ahora mismo estamos {estado}. {biz['name']} atiende "
        f"{biz['days']}, de {open_str}."
    )


def tomar_mensaje(nombre: str, telefono: str, mensaje: str) -> str:
    """Loguea un mensaje/pedido de devolución de llamada a logs/messages.jsonl
    y devuelve una confirmación en español para que el agente se la diga al
    que llama."""
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "epoch": time.time(),
        "timestamp": datetime.now().isoformat(),
        "nombre": nombre,
        "telefono": telefono,
        "mensaje": mensaje,
    }
    path = _LOG_DIR / "messages.jsonl"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return f"Listo, {nombre}, tomé tu mensaje y te van a llamar al {telefono}."


# --------------------------------------------------------------------------- #
# Schemas de Anthropic (tool use) + dispatcher.                                #
#                                                                               #
# Solo tomar_mensaje es una tool real: es la única con side effect (escribe    #
# logs/messages.jsonl). Las preguntas frecuentes y el horario NO son tools --  #
# van embebidas directo en el system prompt (shared/agent_brain.py), así que   #
# no pagan el round-trip extra de tool-use en cada pregunta de ese tipo.       #
# --------------------------------------------------------------------------- #
TOOLS: list[dict[str, Any]] = [
    {
        "name": "tomar_mensaje",
        "description": (
            "Tomar un mensaje o pedido de devolución de llamada cuando no se "
            "puede resolver el pedido del usuario en la llamada (por ejemplo, "
            "si no hay una respuesta en las preguntas frecuentes, o el usuario "
            "pide hablar con una persona). Llamar solo después de tener el "
            "nombre, el teléfono y el mensaje del usuario."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "nombre": {"type": "string", "description": "Nombre del usuario."},
                "telefono": {
                    "type": "string",
                    "description": "Teléfono de contacto del usuario.",
                },
                "mensaje": {
                    "type": "string",
                    "description": "El mensaje o pedido a transmitir.",
                },
            },
            "required": ["nombre", "telefono", "mensaje"],
        },
    },
]

_TOOL_FUNCS = {
    "tomar_mensaje": lambda i: tomar_mensaje(
        i.get("nombre", ""), i.get("telefono", ""), i.get("mensaje", "")
    ),
}


def tools_openai_format() -> list[dict[str, Any]]:
    """TOOLS (arriba, formato Anthropic) -> formato de function-calling de
    OpenAI/Groq: {"type":"function","function":{"name","description",
    "parameters"}}. Usada por shared/agent_brain.py:_stream_groq() -- misma
    idea que agent_deepgram.py:_tools_to_dg_functions() (que usa la forma
    "plana" que pide Deepgram), pero acá con el envoltorio "type"/"function"
    que exige la Chat Completions API. run_tool() de acá abajo sigue siendo
    el dispatcher de ejecución para los dos formatos -- no hay lógica de tool
    duplicada, solo el shape del schema cambia."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        }
        for tool in TOOLS
    ]


def run_tool(name: str, tool_input: dict[str, Any]) -> str:
    """Dispatcher: ejecuta la herramienta pedida por el modelo y devuelve el
    string que se le manda de vuelta como contenido del tool_result.

    No lanza excepciones hacia el caller: cualquier error se devuelve como
    texto para que el modelo pueda seguir la conversación (el caller decide
    si marcarlo is_error en el tool_result)."""
    func = _TOOL_FUNCS.get(name)
    if func is None:
        return f"Herramienta desconocida: {name}."
    try:
        return func(tool_input)
    except Exception as exc:  # noqa: BLE001 - superficie el error al modelo, no lo tira.
        return f"Error al ejecutar la herramienta {name}: {exc}"
