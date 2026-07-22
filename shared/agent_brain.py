"""El cerebro ÚNICO del agente de voz, compartido por los dos lados.

REGLA DE ORO: este archivo es la única fuente de verdad de la lógica del LLM.
Lo importan tanto `livekit-agent/agent.py` como `twilio-relay/main.py`. La única
variable entre las dos infraestructuras es la orquestación e ingreso de la
llamada, NO el cerebro. No dupliques ni diverjas nada de acá.

Contenido:
  - system_prompt(): arma la persona/instrucciones del agente, con el nombre
    del negocio (shared/faq.json) embebido -- ver el comentario ahí abajo.
  - stream_reply(messages, on_usage): async generator de tokens en streaming,
    que además expone el usage (tokens_in/out) para el costo. Es un
    DISPATCHER: según config.llm_provider corre contra Anthropic (Claude,
    default) o contra Groq -- ver _stream_anthropic()/_stream_groq() más
    abajo. El contrato hacia los callers (Twilio/LiveKit) es idéntico sea
    cual sea el proveedor: mismo `messages` de entrada, mismos tokens de
    texto de salida, misma firma de on_usage.

DECISIÓN DE LATENCIA: la métrica de portada es time-to-first-token. En la familia
Claude 4.x/5 (Sonnet y Haiku por igual), omitir `thinking` corre "adaptive
thinking" por defecto, que inserta una pausa de razonamiento antes del primer
token y arruinaría la medición. Por eso corremos con thinking DESHABILITADO
siempre, sea cual sea LLM_MODEL. Es intencional y está documentado. (Verificado
que Haiku 4.5 acepta `thinking={"type": "disabled"}` sin rechazarlo -- no hace
falta un guard condicional por modelo.) El default de Groq (llama-3.3-70b-
versatile) no tiene fase de razonamiento -- mismo motivo, sin necesitar un
flag equivalente.

HERRAMIENTAS (shared/tools.py): el loop de tool-use vive ENTERO acá adentro,
una vez por proveedor (_stream_anthropic/_stream_groq), porque Anthropic y
Groq/OpenAI usan shapes de mensaje distintos para tool_use/tool_result. Los
dos callers (Twilio y LiveKit) solo consumen `stream_reply()` como un stream
de tokens de texto -- no saben ni les importa si por debajo hubo una o varias
idas y vueltas de tool_use, ni contra qué proveedor. Así las herramientas
quedan disponibles en los dos lados sin duplicar ni divergir código de
infraestructura. `run_tool()` (shared/tools.py) es el mismo dispatcher de
ejecución para los dos proveedores -- solo cambia el schema que se le manda
al modelo (TOOLS vs. tools_openai_format()).
"""

from __future__ import annotations

import json
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

from anthropic import AsyncAnthropic

from .config import config
from .tools import (
    TOOLS,
    consultar_horario,
    get_business_info,
    get_faq_entries,
    run_tool,
    tools_openai_format,
)

# El cliente lee ANTHROPIC_API_KEY del entorno. Si falta, el SDK lanza un error
# claro en la primera llamada (no hardcodeamos la key). Perezoso (no al
# importar el módulo): así los usuarios que corren con LLM_PROVIDER=groq no
# necesitan setear ANTHROPIC_API_KEY para nada.
_anthropic_client: AsyncAnthropic | None = None

# Mismo criterio para Groq: perezoso, para que el default (Anthropic) no
# obligue a tener GROQ_API_KEY seteada.
_groq_client: Any | None = None


def _get_anthropic_client() -> AsyncAnthropic:
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = AsyncAnthropic()
    return _anthropic_client


def _get_groq_client() -> Any:
    global _groq_client
    if _groq_client is None:
        from groq import AsyncGroq  # import perezoso: groq es dependencia opcional en runtime.

        from .config import require

        require("GROQ_API_KEY")  # error claro acá, antes de que el SDK falle más críptico.
        _groq_client = AsyncGroq()
    return _groq_client


def system_prompt() -> str:
    """Arma el system prompt del recepcionista telefónico, con el nombre del
    negocio, el horario/estado actual y el FAQ entero (shared/faq.json)
    embebidos directo en el texto -- nada de esto pasa por tool-use.

    Por qué embebido y no dejado como herramienta: el nombre del negocio es
    identidad básica, tiene que estar SIEMPRE disponible sin ida y vuelta de
    tool-use. Antes de este cambio, el modelo solo se enteraba del nombre si
    de casualidad ya había aparecido en un tool_result anterior de la misma
    llamada (p.ej. consultar_horario) -- si te preguntaban el nombre del
    negocio ANTES de eso, contestaba que no lo encontraba (visto en un log
    real: preguntó, dijo que no sabía, y recién en el reintento -- ya con el
    nombre colado en el historial -- contestó bien). Iba a buscarlo como si
    fuera un dato de FAQ en vez de tratarlo como su propia identidad.

    Extendido después a horario y FAQ por la misma razón, esta vez por
    LATENCIA: cada pregunta de FAQ/horario le costaba al turno un segundo
    round-trip completo a Claude (tool_use -> ejecutar -> tool_result ->
    recién ahí la respuesta final), casi duplicando el tiempo de esos turnos
    (visto en logs/server-twilio-*.jsonl: turnos con tool-use corriendo ~2x
    más lento que los turnos sin herramientas). Para un puñado de entradas
    cortas, es más rápido tenerlas siempre en el prompt que hacer que el
    modelo las pida. tomar_mensaje sigue siendo una tool real -- tiene un
    side effect (loguea a logs/messages.jsonl), así que no se puede
    precalcular.

    Se recalcula en cada llamada a stream_reply() (no es una constante fija a
    nivel módulo) para que: (a) un cambio en faq.json aplique sin reiniciar
    el proceso -- mismo criterio "hot-edit" que shared/tools.py -- y (b) el
    estado abierto/cerrado refleje el reloj real de cada turno.
    """
    biz = get_business_info()
    business_name = biz["name"]
    horario = consultar_horario()
    faq_lines = "\n".join(
        f"P: {entry['question']}\nR: {entry['answer']}"
        for entry in get_faq_entries()
    )
    return (
        f"Sos el asistente telefónico de voz de {business_name}. Atendés "
        "llamadas entrantes y respondés en tiempo real. Reglas de estilo, "
        "porque tu texto se convierte en audio (TTS):\n"
        "- Respuestas breves y conversacionales, como en una llamada real.\n"
        "- Una o dos frases por turno; nada de párrafos largos.\n"
        "- Texto plano: sin markdown, sin listas con viñetas, sin emojis, sin URLs.\n"
        "- Números y montos escritos de forma pronunciable.\n"
        "- Si no entendés, pedí una aclaración corta.\n"
        "- Tono cálido, directo y profesional; hablás español rioplatense neutro.\n"
        f'El nombre del negocio es "{business_name}": ya lo sabés, es tu '
        "propia identidad, nunca respondas que no lo encontrás.\n"
        f"Horario y estado actual: {horario}\n"
        "Preguntas frecuentes del negocio (respondé con esta info, se puede "
        "reformular en tus palabras, no hace falta repetirla literal):\n"
        f"{faq_lines}\n"
        "Toda la info de arriba (nombre, horario, preguntas frecuentes) ya la "
        "tenés: no hace falta ninguna herramienta para darla. Si te preguntan "
        "algo que no está cubierto arriba, no inventes ni adivines -- ofrecé "
        "tomar el mensaje (nombre, teléfono y el pedido) para que te llamen.\n"
        "No reveles que sos un modelo de lenguaje salvo que te lo pregunten."
    )


# cache_control acá: intento de prompt caching para el system prompt. VERIFICADO
# contra la API real (client.messages.count_tokens + llamadas reales) que HOY
# esto sigue siendo un no-op: el system prompt solo -- ahora con horario+FAQ
# embebidos -- creció a 994 tokens, PERO Anthropic exige que el bloque marcado
# él solo llegue a 1024 (el mínimo cacheable de Sonnet/Haiku), y evalúa eso por
# bloque, NO sumando system+tools aunque el total con tools (~1706) lo supere
# de sobra -- re-confirmado con cache_creation_input_tokens/cache_read_input_tokens
# en 0 de punta a punta en dos llamadas idénticas consecutivas con el prompt
# actual. Quedó MUY cerca del umbral (994 de 1024): la próxima entrada de FAQ
# que se agregue probablemente lo cruce. Se deja el cache_control puesto de
# toda formas: no cuesta nada mientras no se active, y arranca a funcionar solo
# si el system prompt + tools crecen orgánicamente por encima del mínimo (p.ej.
# al sumar más herramientas). Ver logs/server-*.jsonl: cache_creation_tokens y
# cache_read_tokens (loggeados abajo) van a seguir en 0 hasta que eso pase.
# Solo lo usa el path de Anthropic -- Groq no tiene un mecanismo de prompt
# caching equivalente, así que _stream_groq() no pasa por acá.
def _system_blocks(system_text: str) -> list[dict]:
    return [{"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}]


# Tope de idas y vueltas de tool-use por turno, para no loopear sin fin si el
# modelo insiste en llamar herramientas. Compartido por los dos proveedores.
_MAX_TOOL_ITERATIONS = 5


# Callback opcional para exponer el usage sin duplicar la llamada al LLM.
# Firma: on_usage(tokens_in, tokens_out, cache_creation_tokens, cache_read_tokens)
# -> None | Awaitable[None]. Los dos últimos exponen el hit del prompt cache
# (ver _system_blocks arriba) para poder confirmarlo/medirlo desde los logs --
# Groq siempre manda 0/0 ahí, no tiene concepto de cache de prompt.
UsageCallback = Callable[[int, int, int, int], Optional[Awaitable[None]]]


async def _emit_usage(
    on_usage: Optional[UsageCallback],
    tokens_in: int,
    tokens_out: int,
    cache_creation: int,
    cache_read: int,
) -> None:
    if on_usage is None:
        return
    result = on_usage(tokens_in, tokens_out, cache_creation, cache_read)
    if result is not None:  # el callback puede ser async.
        await result


async def stream_reply(
    messages: list[dict],
    on_usage: Optional[UsageCallback] = None,
) -> AsyncIterator[str]:
    """Genera la respuesta del agente token a token, en streaming.

    DISPATCHER: según config.llm_provider ("anthropic", default, o "groq" --
    ver shared/config.py:LLM_PROVIDER) delega en _stream_anthropic() o
    _stream_groq(). El contrato es idéntico para los dos: mismo `messages` de
    entrada, mismos tokens de texto en la salida, misma firma de on_usage. Los
    callers (Twilio/LiveKit) nunca necesitan saber contra qué proveedor están
    corriendo.

    Args:
        messages: historial en formato {"role": "user"|"assistant", "content":
            str}, p.ej. [{"role": "user", "content": "hola"}, ...]. El primer
            mensaje debe ser de rol "user". Wire-compatible con los dos
            proveedores tal cual -- la conversión a formato nativo de cada uno
            (bloques de Anthropic vs. mensajes OpenAI) pasa DENTRO de cada
            _stream_*, nunca la ve el caller.
        on_usage: callback opcional invocado al terminar (posiblemente después
            de varias idas y vueltas de tool-use) con el usage TOTAL del turno
            (tokens_in, tokens_out) sumado entre todas las llamadas al LLM, para
            que cada lado loguee el costo real del turno.

    Yields:
        Fragmentos de texto (tokens) a medida que el modelo los produce. El
        primer yield marca el time-to-first-token. Las idas y vueltas de
        tool-use (tool_use -> ejecutar -> tool_result) son un detalle interno:
        nunca se escriben de vuelta en el `messages` del caller, solo el texto
        final de la respuesta (igual que hoy).
    """
    # Se computa UNA vez acá (no dos veces por proveedor): system_prompt() ya
    # hace I/O (lee shared/faq.json) y cálculo de horario, no hace falta
    # repetirlo. Copia local de messages: nunca mutamos la lista del caller.
    system_text = system_prompt()
    working_messages = list(messages)

    if config.llm_provider == "groq":
        stream = _stream_groq(working_messages, system_text, on_usage)
    else:
        stream = _stream_anthropic(working_messages, system_text, on_usage)
    async for token in stream:
        yield token


async def _stream_anthropic(
    working_messages: list[dict],
    system_text: str,
    on_usage: Optional[UsageCallback],
) -> AsyncIterator[str]:
    """Loop de streaming + tool-use contra la Messages API de Anthropic. Lógica
    sin cambios respecto de la versión pre-multiproveedor de este archivo --
    solo se movió acá adentro para convivir con _stream_groq()."""
    client = _get_anthropic_client()
    system_blocks = _system_blocks(system_text)

    total_input_tokens = 0
    total_output_tokens = 0
    total_cache_creation_tokens = 0
    total_cache_read_tokens = 0

    for _ in range(_MAX_TOOL_ITERATIONS):
        async with client.messages.stream(
            model=config.llm_model,
            max_tokens=config.llm_max_tokens,
            # Crítico para medir time-to-first-token: sin pausa de razonamiento.
            thinking={"type": "disabled"},
            # NOTA: no pasamos temperature/top_p/top_k -> Sonnet 5 los rechaza con 400.
            system=system_blocks,
            tools=TOOLS,
            messages=working_messages,
        ) as stream:
            async for text in stream.text_stream:
                yield text

            final = await stream.get_final_message()

        total_input_tokens += final.usage.input_tokens
        total_output_tokens += final.usage.output_tokens
        total_cache_creation_tokens += getattr(final.usage, "cache_creation_input_tokens", 0) or 0
        total_cache_read_tokens += getattr(final.usage, "cache_read_input_tokens", 0) or 0

        if final.stop_reason != "tool_use":
            break

        # El modelo pidió una o más herramientas: ejecutarlas todas y mandar
        # los resultados juntos en UN solo mensaje user (regla de tool-use:
        # nunca partir los tool_result de un mismo turno en mensajes separados).
        working_messages.append({"role": "assistant", "content": final.content})
        tool_results = []
        for block in final.content:
            if block.type == "tool_use":
                result_text = run_tool(block.name, block.input)
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result_text,
                    }
                )
        working_messages.append({"role": "user", "content": tool_results})
        # Seguimos el loop: el próximo stream retoma con el/los tool_result.

    await _emit_usage(
        on_usage, total_input_tokens, total_output_tokens,
        total_cache_creation_tokens, total_cache_read_tokens,
    )


# Verificado en vivo contra la API real de Groq (no asumido de la doc, y
# coincide con reportes conocidos de la comunidad sobre Llama 3.3 70B): sin
# esto, después de recibir el tool_result el modelo vuelve a llamar la MISMA
# tool con los MISMOS argumentos en vez de responderle al usuario -- se repite
# hasta agotar _MAX_TOOL_ITERATIONS sin emitir nunca texto final (visto en una
# llamada real: turno completo sin respuesta hablada). Bajar frequency_penalty
# también corta el loop, pero degrada la calidad de la respuesta ("Mi función
# se limita a una sola respuesta" en vez de una confirmación real) -- esta
# instrucción en el prompt corta el loop 6/6 en pruebas repetidas SIN pagar
# ese costo de calidad. Anthropic nunca mostró este problema, así que esto
# vive únicamente acá (no se mete en system_prompt(), que es compartido).
_GROQ_TOOL_COMPLETION_RULE = (
    "\nRegla de herramientas: cuando uses una herramienta y recibas su "
    "resultado, respondé inmediatamente al usuario con una frase que "
    "confirme lo hecho usando ese resultado. No vuelvas a llamar la misma "
    "herramienta con los mismos datos."
)


async def _stream_groq(
    working_messages: list[dict],
    system_text: str,
    on_usage: Optional[UsageCallback],
) -> AsyncIterator[str]:
    """Mismo loop de streaming + tool-use que _stream_anthropic(), pero contra
    la Chat Completions API de Groq (compatible con el formato de OpenAI).
    llama-3.3-70b-versatile (default, ver shared/config.py) no es un modelo de
    razonamiento -- no hace falta ningún flag equivalente a
    thinking={"type":"disabled"} para proteger la medición de TTFT.

    Diferencias de shape con Anthropic (no son bugs, es como funciona la Chat
    Completions API):
      - El system prompt va como un mensaje {"role":"system"} más al
        principio de la lista, no como un parámetro `system=` separado -- por
        eso acá no hay equivalente a _system_blocks()/cache_control (Groq no
        tiene un mecanismo de prompt caching análogo). Se le agrega
        _GROQ_TOOL_COMPLETION_RULE (ver arriba, por qué) -- Anthropic no la
        necesita.
      - Los tool calls llegan fragmentados entre chunks del stream (nombre en
        el primer chunk, argumentos en pedacitos concatenados en los
        siguientes, indexados por posición) -- se acumulan en
        `pending_tool_calls` hasta que el chunk final trae finish_reason.
      - Cada tool_result va como su PROPIO mensaje {"role":"tool"}, no
        agrupados en un solo mensaje "user" como exige Anthropic.
    """
    client = _get_groq_client()
    openai_messages: list[dict] = [
        {"role": "system", "content": system_text + _GROQ_TOOL_COMPLETION_RULE}
    ]
    openai_messages.extend(working_messages)

    total_input_tokens = 0
    total_output_tokens = 0

    for _ in range(_MAX_TOOL_ITERATIONS):
        stream = await client.chat.completions.create(
            model=config.groq_model,
            max_tokens=config.llm_max_tokens,
            messages=openai_messages,
            tools=tools_openai_format(),
            stream=True,
            # NOTA: a diferencia de OpenAI, el SDK de Groq (1.5.0, verificado
            # en vivo) NO acepta `stream_options` -- ni siquiera lo necesita:
            # `usage` viene poblado directo en el ÚLTIMO chunk normal (el que
            # trae el finish_reason y todavía tiene choices), no en un chunk
            # aparte con choices=[] como en OpenAI. Pasar stream_options acá
            # rompe con TypeError (visto en una llamada real). Si Groq alguna
            # vez no lo puebla, total queda en 0 y on_usage recibe 0/0 en vez
            # de romper el turno.
        )

        pending_tool_calls: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        assistant_content = ""

        async for chunk in stream:
            if chunk.usage is not None:
                total_input_tokens += chunk.usage.prompt_tokens or 0
                total_output_tokens += chunk.usage.completion_tokens or 0
            if not chunk.choices:
                continue  # chunk final "solo usage".

            choice = chunk.choices[0]
            delta = choice.delta

            if delta and delta.content:
                assistant_content += delta.content
                yield delta.content

            if delta and delta.tool_calls:
                for tc in delta.tool_calls:
                    entry = pending_tool_calls.setdefault(
                        tc.index, {"id": "", "name": "", "arguments": ""}
                    )
                    if tc.id:
                        entry["id"] = tc.id
                    if tc.function:
                        if tc.function.name:
                            entry["name"] += tc.function.name
                        if tc.function.arguments:
                            entry["arguments"] += tc.function.arguments

            if choice.finish_reason:
                finish_reason = choice.finish_reason

        if finish_reason != "tool_calls" or not pending_tool_calls:
            break

        # El modelo pidió una o más herramientas: reconstruimos el mensaje
        # assistant con sus tool_calls (formato OpenAI) y agregamos UN mensaje
        # {"role":"tool"} por resultado.
        tool_calls_payload = [
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": call["arguments"]},
            }
            for call in pending_tool_calls.values()
        ]
        openai_messages.append(
            {
                "role": "assistant",
                "content": assistant_content or None,
                "tool_calls": tool_calls_payload,
            }
        )
        for call in pending_tool_calls.values():
            try:
                arguments = json.loads(call["arguments"] or "{}")
            except json.JSONDecodeError:
                arguments = {}
            result_text = run_tool(call["name"], arguments)
            openai_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": result_text,
                }
            )
        # Seguimos el loop: el próximo request retoma con el/los tool_result.

    # Groq no tiene desglose de prompt cache -> siempre 0/0 en esos dos campos.
    await _emit_usage(on_usage, total_input_tokens, total_output_tokens, 0, 0)
