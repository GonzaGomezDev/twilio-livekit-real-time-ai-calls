"""Lado Twilio: FastAPI con webhook TwiML + servidor WebSocket de ConversationRelay.

Flujo:
  1. Twilio hace POST a /twiml cuando entra la llamada -> devolvemos TwiML con
     <Connect><ConversationRelay url="wss://.../ws" .../>. Twilio maneja el STT y
     el TTS internamente y abre un WebSocket contra /ws.
  2. En /ws recibimos los mensajes de ConversationRelay:
       - 'setup'    : guardamos el contexto de la llamada (callSid).
       - 'prompt'   : transcript final del usuario -> llamamos al cerebro compartido
                      y devolvemos los tokens como {"type":"text","token":...,"last":bool}
                      para que el TTS de Twilio hable incremental.
       - 'interrupt': barge-in -> cancelamos la generación en curso.
       - 'dtmf'/'error': log mínimo.

Instrumentación (shared.latency): timestamp de llegada del 'prompt', primer token
enviado y último token enviado. IMPORTANTE: el STT y el TTS ocurren DENTRO de
Twilio y no son medibles desde acá; solo instrumentamos el tramo que controlamos
(transcript -> texto de respuesta). La métrica end-to-end comparable se mide por
VAD acústico sobre el WAV estéreo (analysis/), no desde acá.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from xml.sax.saxutils import quoteattr

# Permite importar el paquete `shared/` cuando se corre desde esta carpeta.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.responses import Response  # noqa: E402

from shared.agent_brain import stream_reply  # noqa: E402
from shared.config import config  # noqa: E402
from shared.latency import TurnTimer  # noqa: E402

app = FastAPI(title="Twilio ConversationRelay <-> cerebro compartido")


@app.post("/twiml")
async def twiml(request: Request) -> Response:
    """Devuelve el TwiML que conecta la llamada a ConversationRelay.

    welcomeGreeting, proveedor y voz de TTS salen de la config (env). El STT/TTS
    los maneja Twilio adentro de ConversationRelay.
    """
    if not config.public_ws_host:
        # TODO: setear PUBLIC_WS_HOST (p.ej. el host de ngrok) en .env.
        raise RuntimeError("Falta PUBLIC_WS_HOST: no sé a qué wss:// apuntar el <ConversationRelay>.")

    ws_url = f"wss://{config.public_ws_host}/ws"

    # Atributos configurables por env. quoteattr escapa comillas/caracteres XML.
    attrs = [f"url={quoteattr(ws_url)}"]
    if config.twilio_welcome_greeting:
        attrs.append(f"welcomeGreeting={quoteattr(config.twilio_welcome_greeting)}")
    if config.twilio_tts_provider:
        attrs.append(f"ttsProvider={quoteattr(config.twilio_tts_provider)}")
    if config.twilio_tts_voice:
        attrs.append(f"voice={quoteattr(config.twilio_tts_voice)}")
    if config.twilio_transcription_language:
        # Idioma del STT (Deepgram/Google adentro de ConversationRelay). Sin esto,
        # Twilio defaultea a en-US y nunca reconoce transcripts en español -> el
        # WS de acá no recibe 'prompt' y el agente queda mudo tras el saludo.
        attrs.append(f"transcriptionLanguage={quoteattr(config.twilio_transcription_language)}")
        # Twilio exige transcriptionProvider + speechModel explícitos en cuanto
        # transcriptionLanguage no es el default de la cuenta (si no, error 64101
        # "Incomplete value set... both transcriptionProvider and speechModel are needed").
        attrs.append(f"transcriptionProvider={quoteattr(config.twilio_transcription_provider)}")
        attrs.append(f"speechModel={quoteattr(config.twilio_speech_model)}")
    if config.twilio_speech_timeout:
        # ms de silencio que Twilio espera antes de cerrar el transcript
        # (rango verificado: 600-5000, o "auto" -- default de Twilio si no se
        # manda este atributo). Es parte del gap acústico que sí controlamos
        # desde acá: bajarlo saca aire muerto entre que el que llama termina de
        # hablar y el agente arranca a responder. Independiente del trío de
        # arriba -- no requiere nada más para ser válido.
        attrs.append(f"speechTimeout={quoteattr(config.twilio_speech_timeout)}")

    # <Start><Recording channels="dual"> -> WAV estéreo: canal 0 llamante, canal 1
    # agente. (Se descarga desde la consola/API de Twilio; ver README.) NOTA: el
    # atributo `record` NO existe en <Connect> (dispara warning 12200 y se ignora);
    # el grabado dual se pide con <Start><Recording>, que corre en paralelo y sigue
    # de largo hacia el próximo verbo.
    twiml_doc = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response>"
        "<Start><Recording channels=\"dual\" /></Start>"
        "<Connect>"
        f"<ConversationRelay {' '.join(attrs)} />"
        "</Connect>"
        "</Response>"
    )
    return Response(content=twiml_doc, media_type="text/xml")


class CallSession:
    """Estado por conexión WebSocket de una llamada."""

    def __init__(self, ws: WebSocket) -> None:
        self.ws = ws
        self.call_id = "unknown"
        self.turn_id = 0
        self.history: list[dict] = []  # historial user/assistant para el cerebro.
        self._task: asyncio.Task | None = None  # generación en curso (para barge-in).

    async def handle_setup(self, msg: dict) -> None:
        # ConversationRelay manda callSid y customParameters en 'setup'.
        self.call_id = msg.get("callSid") or msg.get("sessionId") or "unknown"

    async def handle_prompt(self, msg: dict) -> None:
        """Transcript final del usuario -> genera y streamea la respuesta."""
        # Solo procesamos el transcript final (last=True) del usuario.
        if not msg.get("last", True):
            return
        user_text = msg.get("voicePrompt") or msg.get("text") or ""
        if not user_text.strip():
            return

        # Cancelamos cualquier generación previa antes de arrancar otra.
        await self._cancel_active()

        self.turn_id += 1
        self.history.append({"role": "user", "content": user_text})
        self._task = asyncio.create_task(self._respond(self.turn_id, list(self.history)))

    async def _respond(self, turn_id: int, messages: list[dict]) -> None:
        timer = TurnTimer("twilio", self.call_id, turn_id)
        timer.mark("prompt_received")  # llegada del prompt (tramo que controlamos).

        first_sent = False
        collected: list[str] = []

        def _capture_usage(
            tokens_in: int, tokens_out: int, cache_creation: int, cache_read: int
        ) -> None:
            timer.set_usage(tokens_in, tokens_out, cache_creation, cache_read)

        try:
            async for token in stream_reply(messages, on_usage=_capture_usage):
                if not first_sent:
                    timer.mark("first_token_sent")
                    first_sent = True
                collected.append(token)
                await self.ws.send_json({"type": "text", "token": token, "last": False})
            # Señal de fin de respuesta para el TTS de Twilio.
            timer.mark("last_token_sent")
            await self.ws.send_json({"type": "text", "token": "", "last": True})
            # Guardamos la respuesta en el historial para el próximo turno.
            self.history.append({"role": "assistant", "content": "".join(collected)})
        except asyncio.CancelledError:
            # Barge-in: el usuario interrumpió; no cerramos el turno con last=True.
            raise
        finally:
            timer.flush()

    async def handle_interrupt(self, _msg: dict) -> None:
        """Barge-in: el usuario empezó a hablar sobre el TTS -> cancelar generación."""
        await self._cancel_active()

    async def _cancel_active(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    session = CallSession(ws)
    try:
        while True:
            msg = await ws.receive_json()
            msg_type = msg.get("type")
            if msg_type == "setup":
                await session.handle_setup(msg)
            elif msg_type == "prompt":
                await session.handle_prompt(msg)
            elif msg_type == "interrupt":
                await session.handle_interrupt(msg)
            elif msg_type in ("dtmf", "error"):
                print(f"[twilio-relay] {msg_type}: {msg}", file=sys.stderr)
            # otros tipos: se ignoran silenciosamente.
    except WebSocketDisconnect:
        pass
    finally:
        await session._cancel_active()  # noqa: SLF001 - limpieza de la conexión.


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
