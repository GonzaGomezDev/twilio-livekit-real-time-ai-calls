"""Worker de LiveKit Agents que usa la Voice Agent API de Deepgram en vez del
cascade Claude+Deepgram-STT+Cartesia-TTS de agent.py -- co-loca STT+LLM+TTS en
UN runtime orquestado por Deepgram (en vez de cruzar 3 redes de proveedores
separadas por turno: LiveKit Cloud -> nuestro worker -> Anthropic -> Cartesia
-> vuelta), manteniendo Claude Haiku como modelo de "think" (Anthropic es un
provider soportado por Deepgram -- confirmado en vivo contra la API real, no
asumido de la doc).

REGLA: shared/agent_brain.py sigue siendo la fuente de verdad del system
prompt (system_prompt()) y shared/tools.py de las herramientas (TOOLS,
run_tool) -- este archivo NO duplica esa lógica, solo la empaqueta en el
formato que pide el protocolo de Deepgram.

Arquitectura: a diferencia de agent.py (que usa AgentSession con slots
stt=/llm=/tts=), la Voice Agent API de Deepgram NO tiene plugin de LiveKit --
es un WebSocket propio que maneja el loop de audio completo por su cuenta.
Por eso acá se bypassea AgentSession por completo: nos suscribimos
manualmente al audio del participante SIP, lo reenviamos por WS, y
publicamos de vuelta el audio sintetizado que Deepgram nos manda.

Para volver al cerebro Claude+AgentSession de siempre: correr agent.py en vez
de este archivo (mismo LIVEKIT_AGENT_NAME -- es un swap directo, no correr
los dos worker a la vez).

Protocolo verificado EN VIVO (no asumido de la doc) contra
wss://agent.deepgram.com/v1/agent/converse antes de escribir este archivo:
  - agent.think.provider.model = "claude-haiku-4-5" -- NO nuestro id completo
    de Anthropic "claude-haiku-4-5-20251001" (shared/config.py:llm_model):
    Deepgram lo rechaza con {"type":"Error","description":"Invalid
    agent.think settings - model not available"}. "claude-haiku-4-5" sí
    devuelve {"type":"SettingsApplied"}.
  - agent.speak.provider.model = "aura-2-antonia-es" -- única voz de Aura-2
    con acento argentino (developers.deepgram.com/docs/tts-models), matchea
    el "español rioplatense neutro" del system prompt.
  - audio in/out a 48000 Hz linear16 mono -- mismo rate nativo de WebRTC/
    LiveKit, sin resampleo en ningún sentido.
  - El saludo (agent.greeting) lo habla Deepgram automáticamente apenas
    aplica el Settings -- confirmado con audio real de vuelta en la prueba.
    NO hace falta el workaround de session.generate_reply() que sí hizo
    falta en agent.py (ver ahí el comentario sobre por qué).

NOTA sobre latencia loggeada acá (server-livekit-deepgram-<call_id>.jsonl):
es diagnóstico secundario, con la MISMA salvedad que ya vale para Twilio y
para agent.py -- la métrica de portada sigue siendo el gap acústico medido
por analysis/acoustic.py sobre la grabación real. Los nombres de evento de
Deepgram para arrancar/cerrar turno se infirieron de los eventos QUE SÍ
observamos en la prueba de protocolo (ConversationText, AgentAudioDone) --
si en una llamada real aparecen eventos con nombres distintos para esto
(p.ej. UserStartedSpeaking/AgentThinking), ajustar acá.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

# Permite importar el paquete `shared/` cuando se corre desde esta carpeta.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import websockets  # noqa: E402
from livekit import agents, api, rtc  # noqa: E402

from shared.agent_brain import system_prompt  # noqa: E402
from shared.config import config  # noqa: E402
from shared.latency import TurnTimer  # noqa: E402
from shared.tools import TOOLS, get_business_info, run_tool  # noqa: E402

_DEEPGRAM_VOICE_AGENT_URL = "wss://agent.deepgram.com/v1/agent/converse"
_SAMPLE_RATE = 48000
_NUM_CHANNELS = 1

# Verificados en vivo -- ver docstring del módulo antes de tocar.
_SPEAK_MODEL = "aura-2-antonia-es"
_THINK_MODEL = "claude-haiku-4-5"


def _tools_to_dg_functions() -> list[dict]:
    """TOOLS (shared/tools.py, formato Anthropic) -> formato de funciones de
    Deepgram: mismo input_schema, solo cambia el nombre del campo a
    "parameters". Sin "endpoint": las ejecuta el CLIENTE (_handle_function_calls
    acá abajo), no la infra de Deepgram -- necesario para tomar_mensaje, que
    escribe a logs/messages.jsonl local."""
    return [
        {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["input_schema"],
        }
        for tool in TOOLS
    ]


def _build_settings() -> dict:
    biz = get_business_info()
    greeting = f"Hola, bienvenido a {biz['name']}. ¿En qué te puedo ayudar?"
    return {
        "type": "Settings",
        "audio": {
            "input": {"encoding": "linear16", "sample_rate": _SAMPLE_RATE},
            "output": {
                "encoding": "linear16",
                "sample_rate": _SAMPLE_RATE,
                "container": "none",
            },
        },
        "agent": {
            "language": "es",
            "greeting": greeting,
            "listen": {"provider": {"type": "deepgram", "model": "nova-2-general"}},
            "think": {
                "provider": {"type": "anthropic", "model": _THINK_MODEL},
                "prompt": system_prompt(),
                "functions": _tools_to_dg_functions(),
            },
            "speak": {"provider": {"type": "deepgram", "model": _SPEAK_MODEL}},
        },
    }


class DeepgramVoiceAgentBridge:
    """Puentea un room de LiveKit con el WebSocket de Deepgram Voice Agent:
    audio del participante SIP -> Deepgram (Media), audio sintetizado de
    Deepgram -> track publicado en el room. Sin AgentSession -- ver docstring
    del módulo sobre por qué (la Voice Agent API no tiene plugin LiveKit)."""

    def __init__(self, ctx: agents.JobContext) -> None:
        self._ctx = ctx
        self._call_id = ctx.room.name
        self._ws: websockets.WebSocketClientProtocol | None = None
        self._source = rtc.AudioSource(_SAMPLE_RATE, _NUM_CHANNELS)
        self._turn_id = 0
        self._timer: TurnTimer | None = None
        self._agent_speaking = False

    async def run(self) -> None:
        api_key = os.environ["DEEPGRAM_API_KEY"]
        async with websockets.connect(
            _DEEPGRAM_VOICE_AGENT_URL,
            additional_headers={"Authorization": f"Token {api_key}"},
        ) as ws:
            self._ws = ws
            await ws.send(json.dumps(_build_settings()))

            # Publicamos el track del agente ANTES de necesitarlo -- capturar
            # frames en un source no publicado no le llega a nadie.
            track = rtc.LocalAudioTrack.create_audio_track("agent-voice", self._source)
            await self._ctx.room.local_participant.publish_track(
                track,
                rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE),
            )

            await asyncio.gather(
                self._pump_room_audio_to_deepgram(),
                self._pump_deepgram_to_room(),
            )

    async def _pump_room_audio_to_deepgram(self) -> None:
        """SIP participant -> Deepgram: reenvía cada frame del que llama como
        bytes crudos linear16 en un mensaje binario ("Media" implícito -- el
        protocolo no envuelve el audio en JSON, es el frame binario tal cual).
        Verificado en una llamada real: ~9000 frames (~90s) enviados sin
        cortes, sin CLIENT_MESSAGE_TIMEOUT."""
        track = await self._wait_for_remote_audio_track()
        stream = rtc.AudioStream(track, sample_rate=_SAMPLE_RATE, num_channels=_NUM_CHANNELS)
        async for event in stream:
            await self._ws.send(bytes(event.frame.data))

    async def _wait_for_remote_audio_track(self) -> rtc.Track:
        room = self._ctx.room
        # Puede que ya esté publicado/suscripto para cuando arrancamos (el
        # participante SIP suele estar conectado desde antes de esto).
        for participant in room.remote_participants.values():
            for pub in participant.track_publications.values():
                if pub.kind == rtc.TrackKind.KIND_AUDIO and pub.track is not None:
                    return pub.track

        fut: asyncio.Future[rtc.Track] = asyncio.get_event_loop().create_future()

        def _on_subscribed(
            track: rtc.Track, pub: rtc.RemoteTrackPublication, _participant
        ) -> None:
            if pub.kind == rtc.TrackKind.KIND_AUDIO and not fut.done():
                fut.set_result(track)

        room.on("track_subscribed", _on_subscribed)
        try:
            return await fut
        finally:
            room.off("track_subscribed", _on_subscribed)

    async def _pump_deepgram_to_room(self) -> None:
        """Deepgram -> room: procesa todos los mensajes del WS -- binarios
        (audio sintetizado, se publica en self._source) y texto (JSON, control/
        function-calling/latencia)."""
        async for msg in self._ws:
            if isinstance(msg, (bytes, bytearray)):
                await self._on_audio_out(bytes(msg))
            else:
                await self._on_control_message(json.loads(msg))

    async def _on_audio_out(self, data: bytes) -> None:
        if not self._agent_speaking:
            self._agent_speaking = True
            if self._timer is not None:
                self._timer.mark("agent_speech_start")
        samples_per_channel = len(data) // 2  # int16 mono: 2 bytes/sample.
        frame = rtc.AudioFrame(
            data=data,
            sample_rate=_SAMPLE_RATE,
            num_channels=_NUM_CHANNELS,
            samples_per_channel=samples_per_channel,
        )
        await self._source.capture_frame(frame)

    async def _on_control_message(self, msg: dict) -> None:
        msg_type = msg.get("type")

        if msg_type == "ConversationText":
            if msg.get("role") == "user":
                # Si el turno anterior todavía no recibió su AgentAudioDone
                # (el que llama volvió a hablar antes de que termine de
                # sonar la respuesta previa -- barge-in / doble turno rápido),
                # flushearlo YA con lo que tenga en vez de pisarlo y perder
                # el dato entero. Visto en una llamada real: turn_id=3
                # desapareció del log porque quedó pisado por turn_id=4 sin
                # haber recibido nunca su propio AgentAudioDone.
                if self._timer is not None:
                    self._timer.flush()
                # Transcript finalizado del que llama -- lo más cercano a
                # "user_speech_end" que exponen los eventos ya confirmados.
                self._turn_id += 1
                self._timer = TurnTimer(
                    "livekit-deepgram", self._call_id, self._turn_id
                )
                self._timer.mark("user_speech_end")
                self._agent_speaking = False

        elif msg_type == "AgentAudioDone":
            if self._timer is not None:
                self._timer.mark("agent_audio_done")
                self._timer.flush()
                self._timer = None

        elif msg_type == "FunctionCallRequest":
            await self._handle_function_calls(msg)

        elif msg_type == "Error":
            print(f"[agent_deepgram] Error de Deepgram: {msg}", file=sys.stderr)

        # Welcome / SettingsApplied / History / etc.: informativos, sin acción.

    async def _handle_function_calls(self, msg: dict) -> None:
        for fn in msg.get("functions", []):
            name = fn.get("name", "")
            call_id = fn.get("id", "")
            try:
                arguments = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                arguments = {}
            result_text = run_tool(name, arguments)
            await self._ws.send(
                json.dumps(
                    {
                        "type": "FunctionCallResponse",
                        "id": call_id,
                        "name": name,
                        "content": result_text,
                    }
                )
            )


# --------------------------------------------------------------------------- #
# Grabación: track egress por separado (usuario SIP y agente), MISMO patrón   #
# que agent.py:_start_track_egress -- para que analysis/acoustic.py funcione  #
# igual comparando este path contra el cascade Claude y contra Twilio.        #
# --------------------------------------------------------------------------- #
async def _start_track_egress(ctx: agents.JobContext) -> None:
    cf_vars = {
        "access_key": os.environ.get("CF_ACCESS_KEY_ID"),
        "secret": os.environ.get("CF_SECRET_ACCESS_KEY"),
        "endpoint": os.environ.get("CF_SECRET_S3_API_ENDPOINT"),
        "bucket": os.environ.get("CF_BUCKET_NAME"),
    }
    missing = [k for k, v in cf_vars.items() if not v]
    if missing:
        raise RuntimeError(f"Faltan variables CF_* en .env para el track egress: {missing}")

    s3 = api.S3Upload(
        access_key=cf_vars["access_key"],
        secret=cf_vars["secret"],
        region="auto",
        endpoint=cf_vars["endpoint"],
        bucket=cf_vars["bucket"],
        force_path_style=True,
    )
    lkapi = api.LiveKitAPI()
    started: set[str] = set()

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
            print(f"[agent_deepgram] egress {role} iniciado (track {track_sid})", file=sys.stderr)
        except Exception as exc:  # no tira la llamada si el egress falla.
            print(f"[agent_deepgram] egress {role} falló (track {track_sid}): {exc}", file=sys.stderr)

    def _on_local_track_published(publication: rtc.LocalTrackPublication, _track) -> None:
        if publication.kind == rtc.TrackKind.KIND_AUDIO:
            asyncio.create_task(_egress_for(publication.sid, "agent"))

    def _on_track_published(publication: rtc.RemoteTrackPublication, _participant) -> None:
        if publication.kind == rtc.TrackKind.KIND_AUDIO:
            asyncio.create_task(_egress_for(publication.sid, "user"))

    ctx.room.on("local_track_published", _on_local_track_published)
    ctx.room.on("track_published", _on_track_published)

    for participant in ctx.room.remote_participants.values():
        for pub in participant.track_publications.values():
            if pub.kind == rtc.TrackKind.KIND_AUDIO:
                asyncio.create_task(_egress_for(pub.sid, "user"))


# --------------------------------------------------------------------------- #
# Entrypoint del worker.                                                        #
# --------------------------------------------------------------------------- #
async def entrypoint(ctx: agents.JobContext) -> None:
    await ctx.connect()

    try:
        await _start_track_egress(ctx)
    except Exception as exc:  # no bloquea la llamada si el egress falla.
        print(f"[agent_deepgram] track egress no iniciado: {exc}", file=sys.stderr)

    bridge = DeepgramVoiceAgentBridge(ctx)
    await bridge.run()


if __name__ == "__main__":
    # Mismo LIVEKIT_AGENT_NAME que agent.py a propósito -- correr este
    # archivo o agent.py es un swap directo, nunca los dos workers a la vez.
    agents.cli.run_app(
        agents.WorkerOptions(
            entrypoint_fnc=entrypoint,
            agent_name=config.livekit_agent_name,
        )
    )
