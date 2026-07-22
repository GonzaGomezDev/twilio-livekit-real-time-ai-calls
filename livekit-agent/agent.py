"""Worker de LiveKit Agents para el lado LiveKit de la comparación.

Pipeline: Deepgram (STT) -> cerebro compartido (Claude, streaming) -> Cartesia
(TTS) -> Silero (VAD). El LLM NO usa el plugin de LLM directo de LiveKit: se
enchufa `shared.agent_brain.stream_reply` mediante una subclase custom de
`llm.LLM`, para que el código del cerebro sea EXACTAMENTE el mismo que en el lado
Twilio.

El participante entrante es la pata SIP (el llamante). Su track de audio es el
input de usuario del pipeline; no cambia la lógica del cerebro, solo el origen del
audio (participante SIP en vez de cliente web).

Instrumentación (shared.latency): por turno se loguea fin de utterance del
usuario, primer token del LLM, LLM completo, primer byte de TTS y el total
time-to-first-audio, enganchando el evento `metrics_collected` de la sesión.

Grabación: se lanza track egress por separado para el track del participante SIP
(usuario) y el track publicado por el agente; luego analysis/stereo_from_tracks.py
los combina en un WAV estéreo canal 0=usuario / canal 1=agente.

NOTA de versión: escrito contra livekit-agents 1.x. Los nombres de la API del
LLM custom (`chat`, `LLMStream._run`, `ChatChunk`, `ChoiceDelta`) corresponden a
esa serie; si actualizás el pin, revisá que sigan vigentes.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

# Permite importar el paquete `shared/` cuando se corre el worker desde esta carpeta.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from livekit import agents, api, rtc  # noqa: E402
from livekit.agents import DEFAULT_API_CONNECT_OPTIONS, Agent, AgentSession, llm, metrics  # noqa: E402
from livekit.plugins import cartesia, deepgram, silero  # noqa: E402

from shared.agent_brain import stream_reply, system_prompt  # noqa: E402
from shared.config import config  # noqa: E402
from shared.latency import TurnTimer  # noqa: E402


# --------------------------------------------------------------------------- #
# LLM custom: envuelve el cerebro compartido (stream_reply) en la interfaz de   #
# LiveKit. NO duplica lógica del LLM: solo adapta el streaming de tokens.        #
# --------------------------------------------------------------------------- #
def _chatctx_to_anthropic(chat_ctx: llm.ChatContext) -> list[dict]:
    """Convierte el ChatContext de LiveKit a mensajes en formato Anthropic.

    El system prompt lo pone shared.agent_brain, así que acá filtramos solo los
    turnos user/assistant y aplanamos el contenido a texto.
    """
    messages: list[dict] = []
    for item in chat_ctx.items:
        role = getattr(item, "role", None)
        if role not in ("user", "assistant"):
            continue  # system/otros: el system lo maneja el cerebro compartido.
        text = item.text_content if hasattr(item, "text_content") else None
        if not text:
            continue
        messages.append({"role": role, "content": text})
    # Anthropic exige que el primer mensaje sea de rol "user".
    while messages and messages[0]["role"] != "user":
        messages.pop(0)
    if not messages:
        # Saludo inicial: entrypoint() dispara session.generate_reply() apenas
        # arranca la sesión, ANTES de que el que llama diga nada, para que el
        # agente hable primero (sin esto, la llamada arranca en silencio total
        # -- visto en un log real: conectó, no hubo ni un "received user
        # transcript", y cortaron ~17s después). Esa llamada mete sus
        # "instructions" en el chat_ctx como un item role="system" (LiveKit),
        # que el filtro de arriba descarta a propósito -- así que si no queda
        # NINGÚN mensaje real, esto es ese primer turno: sembramos un "user"
        # neutro (Anthropic exige que el primer mensaje sea "user") para que
        # el cerebro genere el saludo. Nunca se le muestra a nadie ni se
        # loguea como si el que llama lo hubiese dicho.
        messages.append({"role": "user", "content": "(Recién se conectó la llamada.)"})
    return messages


class SharedBrainLLM(llm.LLM):
    """LLM de LiveKit que delega en el cerebro compartido de shared/."""

    def __init__(self) -> None:
        super().__init__()

    def chat(self, *, chat_ctx, tools=None, conn_options=DEFAULT_API_CONNECT_OPTIONS, tool_choice=None, **kwargs) -> "SharedBrainStream":
        # conn_options es keyword-only y OBLIGATORIO en LLMStream.__init__ desde
        # livekit-agents 1.x -- si no se reenvía acá, la sesión explota en el
        # primer turno con "TypeError: LLMStream.__init__() missing 1 required
        # keyword-only argument: 'conn_options'" (visto en un log real).
        return SharedBrainStream(self, chat_ctx=chat_ctx, tools=[], conn_options=conn_options)


class SharedBrainStream(llm.LLMStream):
    """Stream que emite los tokens de shared.agent_brain.stream_reply."""

    async def _run(self) -> None:
        messages = _chatctx_to_anthropic(self._chat_ctx)
        usage_box: dict[str, int] = {}

        def _capture_usage(tokens_in: int, tokens_out: int, _cc: int, _cr: int) -> None:
            # _cc/_cr (cache_creation/cache_read): la métrica de LiveKit (LLMMetrics,
            # ver LatencyReporter abajo) no tiene desglose de cache, así que no hay
            # dónde loguearlos de este lado -- se ignoran acá a propósito.
            usage_box["input"] = tokens_in
            usage_box["output"] = tokens_out

        async for token in stream_reply(messages, on_usage=_capture_usage):
            self._event_ch.send_nowait(
                llm.ChatChunk(
                    id="shared-brain",
                    delta=llm.ChoiceDelta(role="assistant", content=token),
                )
            )

        # Reportamos el usage como métrica de la sesión para el costo por llamada.
        if usage_box:
            self._event_ch.send_nowait(
                llm.ChatChunk(
                    id="shared-brain",
                    usage=llm.CompletionUsage(
                        completion_tokens=usage_box.get("output", 0),
                        prompt_tokens=usage_box.get("input", 0),
                        total_tokens=usage_box.get("input", 0) + usage_box.get("output", 0),
                    ),
                )
            )


# --------------------------------------------------------------------------- #
# Instrumentación de latencia por turno vía el evento metrics_collected.         #
# Acumulamos las métricas de un turno y las volcamos con TurnTimer cuando        #
# llega la métrica de TTS (fin del ciclo STT->LLM->TTS de ese turno).            #
# --------------------------------------------------------------------------- #
class LatencyReporter:
    """Traduce las métricas de LiveKit a los stages de shared.latency."""

    def __init__(self, call_id: str) -> None:
        self._call_id = call_id
        self._turn_id = 0
        # Buffer del turno en curso: deltas en segundos relativos al fin de utterance.
        self._eou_delay: float | None = None      # end-of-utterance -> respuesta
        self._llm_ttft: float | None = None       # time-to-first-token del LLM
        self._llm_duration: float | None = None   # duración total del LLM
        self._tts_ttfb: float | None = None        # primer byte de TTS
        self._tokens_in: int | None = None         # usage del LLM (para costo)
        self._tokens_out: int | None = None

    def on_metrics(self, ev: metrics.MetricsCollectedEvent) -> None:
        m = ev.metrics
        if isinstance(m, metrics.EOUMetrics):
            self._eou_delay = m.end_of_utterance_delay
        elif isinstance(m, metrics.LLMMetrics):
            self._llm_ttft = m.ttft
            self._llm_duration = m.duration
            self._tokens_in = getattr(m, "prompt_tokens", None)
            self._tokens_out = getattr(m, "completion_tokens", None)
        elif isinstance(m, metrics.TTSMetrics):
            self._tts_ttfb = m.ttfb
            self._flush_turn()

    def _flush_turn(self) -> None:
        """Escribe la línea del turno: EOU, primer token, LLM completo, TTS, TTFA."""
        self._turn_id += 1
        timer = TurnTimer("livekit", self._call_id, self._turn_id)
        # Construimos una línea temporal coherente a partir de deltas (en ms).
        # t=0 es el fin de la utterance del usuario.
        timer.mark("user_utterance_end")
        t = 0.0
        if self._eou_delay is not None:
            t += self._eou_delay  # tiempo hasta que arranca el procesamiento.
        if self._llm_ttft is not None:
            _mark_at(timer, "llm_first_token", t + self._llm_ttft)
        if self._llm_duration is not None:
            _mark_at(timer, "llm_complete", t + self._llm_duration)
        # time-to-first-audio = fin de utterance -> primer byte de TTS reproducible.
        if self._tts_ttfb is not None:
            ttfa = t + (self._llm_ttft or 0.0) + self._tts_ttfb
            _mark_at(timer, "tts_first_byte", ttfa)
            _mark_at(timer, "time_to_first_audio", ttfa)
        if self._tokens_in is not None and self._tokens_out is not None:
            timer.set_usage(self._tokens_in, self._tokens_out)
        timer.flush()
        # Reset para el próximo turno.
        self._eou_delay = self._llm_ttft = self._llm_duration = self._tts_ttfb = None
        self._tokens_in = self._tokens_out = None


def _mark_at(timer: TurnTimer, stage: str, delta_s: float) -> None:
    """Registra un stage a `delta_s` segundos del t0, sin depender del reloj real.

    TurnTimer usa monotonic internamente; acá inyectamos deltas ya calculados
    a partir de las métricas de LiveKit escribiéndolos directo en su buffer.
    """
    if timer._t0 is None:  # noqa: SLF001 - uso interno controlado del test bench.
        timer.mark(stage)
        return
    timer._stages.setdefault(stage, timer._t0 + delta_s)  # noqa: SLF001


# --------------------------------------------------------------------------- #
# Prewarm: corre UNA vez por proceso worker (no por llamada), antes de que      #
# empiece a aceptar jobs -- ver entrypoint() más abajo sobre por qué importa.   #
# --------------------------------------------------------------------------- #
def prewarm(proc: agents.JobProcess) -> None:
    """Precarga el modelo de Silero VAD (silero.VAD.load(), ~125ms medido en
    vivo en esta máquina) UNA sola vez al arrancar el proceso worker, en vez de
    en cada entrypoint() -- guardado en proc.userdata para que entrypoint() lo
    reuse. Es una fracción chica del "initial delay" que muestran los logs
    acústicos (ver comentario de timing en entrypoint()), pero es el único
    tramo confirmado evitable sin tocar la lógica de sesión: no hay motivo
    para pagarlo por llamada."""
    proc.userdata["vad"] = silero.VAD.load()


# --------------------------------------------------------------------------- #
# Entrypoint del worker.                                                        #
# --------------------------------------------------------------------------- #
async def entrypoint(ctx: agents.JobContext) -> None:
    # Timing de ARRANQUE de sesión (distinto de shared/latency.py:TurnTimer,
    # que solo mide turnos YA en curso vía las métricas de LiveKit -- el
    # turno 1/greeting nunca tiene EOUMetrics real, así que su "llm_first_token"
    # solo capturaba el LLM en sí, sin ver nada de lo que pasa ANTES). Se vio en
    # una llamada real (acoustic-livekit-call_+15626141921_5Ytc9bw763M6.jsonl)
    # un gap de ~7.7s entre el arranque de la grabación y el primer audio del
    # saludo, mientras que el LLM de ESE turno (server-livekit-*.jsonl) tardó
    # apenas 994ms de time-to-first-token -- o sea, el cuello de botella está
    # ACÁ, antes de que stream_reply() siquiera arranque, no en el proveedor de
    # LLM. Estos marks identifican en qué tramo (connect/session.start/
    # generate_reply) se va el tiempo en la próxima llamada real.
    t0 = time.monotonic()
    print(f"[livekit-agent] entrypoint arrancó (job {ctx.job.id})", file=sys.stderr)

    await ctx.connect()
    print(f"[livekit-agent] ctx.connect() listo (+{time.monotonic() - t0:.2f}s)", file=sys.stderr)

    call_id = ctx.room.name  # un room por llamada (dispatch rule individual).

    session = AgentSession(
        # STT: Deepgram (lee DEEPGRAM_API_KEY del env). Sin language= explícito
        # defaultea a en-US y transcribe español como inglés fonético (visto en
        # un log real: "Hola?" -> "Hello?"). es-419 (no es-MX: no está en la
        # lista de DeepgramLanguages del plugin) + nova-2-general, mismo modelo
        # ya probado en el lado Twilio para es-MX.
        stt=deepgram.STT(language="es-419", model="nova-2-general"),
        llm=SharedBrainLLM(),        # LLM: cerebro compartido (Claude o Groq, streaming).
        # TTS: Cartesia (lee CARTESIA_API_KEY del env). Sin language=/voice=
        # explícitos defaultea a inglés (language="en", voz en inglés). Voice id
        # real obtenido de GET /voices/?language=es de la cuenta (Cartesia usa
        # UUIDs, no nombres -- no hay forma de adivinarlo): "Marcos - Steady
        # Advisor", tono acorde al system prompt ("cálido, directo y profesional").
        tts=cartesia.TTS(language="es", voice="13ff5deb-2591-42ad-a356-63a04e524411"),
        # VAD: Silero, precargado UNA vez por proceso en prewarm() (arriba) en
        # vez de silero.VAD.load() acá -- evita pagar la carga del modelo en
        # cada llamada. ctx.proc.userdata lo expone tal cual lo dejó prewarm().
        vad=ctx.proc.userdata["vad"],
        # Arranca la generación del LLM de forma especulativa sobre transcripts
        # PRELIMINARES de Deepgram (interim_results=True por default en el STT
        # de arriba), antes de que termine el endpointing -- se superpone con
        # la espera de fin de turno en vez de arrancar después. Si el transcript
        # final termina coincidiendo con el preliminar, LiveKit reusa esa
        # generación ya en curso; si no coincide, la descarta y arranca una
        # normal (fallback exacto al comportamiento de hoy). Costo acotado: en
        # el peor caso, una llamada a Claude desperdiciada cuando el transcript
        # preliminar estaba mal -- nunca más lento que sin esto. Default es
        # False; verificado en el código instalado (voice/agent_activity.py).
        preemptive_generation=True,
    )

    reporter = LatencyReporter(call_id)

    @session.on("metrics_collected")
    def _on_metrics(ev: metrics.MetricsCollectedEvent) -> None:
        reporter.on_metrics(ev)

    # --- Grabación: track egress por separado (usuario SIP y agente) --- #
    # Se combinan luego en analysis/stereo_from_tracks.py a WAV estéreo.
    try:
        await _start_track_egress(ctx)
    except Exception as exc:  # no bloquea la llamada si el egress falla.
        print(f"[livekit-agent] track egress no iniciado: {exc}", file=sys.stderr)

    await session.start(
        agent=Agent(instructions=system_prompt()),
        room=ctx.room,
    )
    print(f"[livekit-agent] session.start() listo (+{time.monotonic() - t0:.2f}s)", file=sys.stderr)
    # A diferencia de Twilio (TWILIO_WELCOME_GREETING lo habla ConversationRelay
    # solo), acá nadie saluda primero si no se lo pedimos explícitamente -- el
    # agente se queda mudo esperando que hable el que llama. Sin esto, una
    # llamada real termina en silencio total y cuelgan sin que quede ningún
    # transcript logueado (visto en un log real: conectó, arrancó el track
    # egress, y ~17s después cortó sin una sola línea de "received user
    # transcript"). Sin instructions=: ese kwarg se mete en el chat_ctx como
    # item role="system", que _chatctx_to_anthropic descarta a propósito (ver
    # ahí el porqué) -- el saludo en sí sale del system prompt de siempre
    # (shared/agent_brain.py:system_prompt()), no hace falta repetirlo acá.
    # generate_reply() no es coroutine -- dispara la respuesta en background y
    # devuelve un SpeechHandle al toque, no hace falta await.
    session.generate_reply()
    print(f"[livekit-agent] generate_reply() disparado (+{time.monotonic() - t0:.2f}s)", file=sys.stderr)


async def _start_track_egress(ctx: agents.JobContext) -> None:
    """Lanza track egress por separado para el track del usuario (SIP) y el
    track publicado por el agente, subiendo cada uno a Cloudflare R2 (S3-
    compatible). Quedan en el bucket como "<room_name>/user.ogg" y
    "<room_name>/agent.ogg" -- bajalos y combinalos con
    analysis/stereo_from_tracks.py a recordings/livekit-<call_id>.wav antes de
    correr analysis/acoustic.py (mismo flujo que el lado Twilio).

    LiveKit Cloud corre el egress en SU infraestructura, no en esta máquina --
    por eso el destino tiene que ser storage en la nube (acá R2) y no un
    filepath local (DirectFileOutput.filepath con solo un path no sirve en
    Cloud, ver README).

    Por qué event-driven (Room.on) en vez de solo iterar tracks ya publicados:
    en el momento en que esta función corre (ANTES de session.start()), el
    track del AGENTE todavía no existe -- session.start() es lo que arranca el
    pipeline de TTS que lo publica. "local_track_published" cubre el track del
    agente cuando aparezca más tarde; "track_published" + el loop inicial
    cubren el track del participante SIP (que para acá ya suele estar
    publicado, dado que ctx.connect() ya corrió).
    """
    cf_vars = {
        "account_id": os.environ.get("CF_ACCOUNT_ID"),
        "access_key": os.environ.get("CF_ACCESS_KEY_ID"),
        "secret": os.environ.get("CF_SECRET_ACCESS_KEY"),
        "endpoint": os.environ.get("CF_SECRET_S3_API_ENDPOINT"),
        "bucket": os.environ.get("CF_BUCKET_NAME"),
    }
    missing = [k for k, v in cf_vars.items() if not v]
    if missing:
        raise RuntimeError(
            f"Faltan variables CF_* en .env para el track egress: {missing} "
            "(ver README, sección de grabación LiveKit)."
        )

    s3 = api.S3Upload(
        access_key=cf_vars["access_key"],
        secret=cf_vars["secret"],
        # R2 no tiene regiones reales; "auto" es la convención de Cloudflare.
        region="auto",
        endpoint=cf_vars["endpoint"],
        bucket=cf_vars["bucket"],
        # CF_SECRET_S3_API_ENDPOINT es el endpoint de CUENTA
        # (https://<account_id>.r2.cloudflarestorage.com), sin el bucket en el
        # subdominio -- eso es direccionamiento path-style, no virtual-hosted.
        # Sin esto, el egress arma la URL virtual-hosted (bucket.<endpoint>) y
        # falla.
        force_path_style=True,
    )
    lkapi = api.LiveKitAPI()
    started: set[str] = set()  # evita pedir egress dos veces para el mismo track.

    async def _egress_for(track_sid: str, role: str) -> None:
        if track_sid in started:
            return
        started.add(track_sid)
        try:
            await lkapi.egress.start_track_egress(
                api.TrackEgressRequest(
                    room_name=ctx.room.name,
                    track_id=track_sid,
                    file=api.DirectFileOutput(
                        filepath=f"{ctx.room.name}/{role}.ogg",
                        s3=s3,
                    ),
                )
            )
            print(f"[livekit-agent] egress {role} iniciado (track {track_sid})", file=sys.stderr)
        except Exception as exc:  # no tira la llamada si el egress falla.
            print(f"[livekit-agent] egress {role} falló (track {track_sid}): {exc}", file=sys.stderr)

    def _on_local_track_published(publication: rtc.LocalTrackPublication, _track) -> None:
        # El propio agente (TTS) es el "local participant" del room.
        if publication.kind == rtc.TrackKind.KIND_AUDIO:
            asyncio.create_task(_egress_for(publication.sid, "agent"))

    def _on_track_published(publication: rtc.RemoteTrackPublication, _participant) -> None:
        # Cualquier participante remoto nuevo (acá: el que llama por SIP).
        if publication.kind == rtc.TrackKind.KIND_AUDIO:
            asyncio.create_task(_egress_for(publication.sid, "user"))

    ctx.room.on("local_track_published", _on_local_track_published)
    ctx.room.on("track_published", _on_track_published)

    # El participante SIP típicamente ya publicó su mic para cuando esta
    # función corre (después de ctx.connect()) -- el listener de arriba solo
    # agarra publicaciones FUTURAS, así que cubrimos las que ya existen acá.
    for participant in ctx.room.remote_participants.values():
        for pub in participant.track_publications.values():
            if pub.kind == rtc.TrackKind.KIND_AUDIO:
                asyncio.create_task(_egress_for(pub.sid, "user"))


if __name__ == "__main__":
    # Registramos el worker por AGENT NAME para que la dispatch rule del SIP
    # inbound lo despache al room de cada llamada entrante.
    agents.cli.run_app(
        agents.WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
            agent_name=config.livekit_agent_name,
        )
    )
