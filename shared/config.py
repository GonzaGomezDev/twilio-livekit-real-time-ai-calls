"""Carga de configuración desde el entorno para el banco de pruebas.

Regla: NADA de secretos con default. Las API keys se leen del entorno y, si
faltan, `require()` lanza un error claro en el momento de usarlas -- nunca se
hardcodean ni se les pone un valor por defecto.

Los valores NO-secretos (model id, precios del LLM, parámetros de VAD) sí tienen
defaults razonables porque no son sensibles y hacen que el banco corra sin
configuración extra.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

try:  # dotenv es opcional; útil en dev local, no requerido en prod/containers.
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - dotenv no instalado
    pass


def require(name: str) -> str:
    """Devuelve un secreto del entorno o lanza un error explícito si falta."""
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"Falta la variable de entorno requerida '{name}'. "
            f"Copiá .env.example a .env y completá el valor. (Ver README.)"
        )
    return value


def _get(name: str, default: str) -> str:
    return os.environ.get(name) or default


def _get_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw else default


def _get_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw else default


@dataclass(frozen=True)
class Config:
    """Configuración no-secreta del banco. Los secretos se piden con require()."""

    # --- LLM (cerebro compartido) ---
    # El usuario pidió "Claude Sonnet"; usamos el id actual, parametrizable por env.
    llm_model: str
    llm_max_tokens: int
    # Precios por millón de tokens, para el costo estimado por llamada.
    llm_price_input_per_mtok: float
    llm_price_output_per_mtok: float
    # "anthropic" (default) o "groq" -- ver shared/agent_brain.py:stream_reply()
    # para el dispatch. Es por-proceso: LiveKit y Twilio corren procesos
    # separados, así que se puede tener uno en Groq y el otro en Claude a la
    # vez seteando esta env var distinto al lanzar cada uno (no hace falta
    # tocar código para el A/B).
    llm_provider: str
    groq_model: str
    groq_price_input_per_mtok: float
    groq_price_output_per_mtok: float

    # --- VAD acústico (analysis/) ---
    vad_aggressiveness: int  # webrtcvad: 0 (menos agresivo) a 3 (más).
    vad_frame_ms: int        # webrtcvad soporta 10, 20 o 30 ms.
    min_gap_ms: float        # gaps por debajo -> solapamiento/barge-in, se descartan.
    max_gap_ms: float        # gaps por encima -> absurdos (silencio largo), se descartan.

    # --- Twilio ConversationRelay (config no-secreta, se pasa a la TwiML) ---
    twilio_tts_provider: str
    twilio_tts_voice: str
    twilio_welcome_greeting: str
    twilio_transcription_language: str  # idioma del STT (BCP-47), p.ej. es-MX.
    # Twilio exige transcriptionProvider + speechModel explícitos apenas
    # transcriptionLanguage se aleja del default de la cuenta (error 64101 si falta).
    twilio_transcription_provider: str
    twilio_speech_model: str
    # ms de silencio que Twilio espera antes de cerrar el transcript (600-5000,
    # o "auto"). String (no int) para que "auto" siga siendo un valor válido.
    # Independiente del trío de arriba -- Twilio no lo exige junto a nada más.
    twilio_speech_timeout: str
    public_ws_host: str  # host público (ngrok) donde escucha el WebSocket /ws.

    # --- LiveKit (nombre de agente, no es secreto) ---
    livekit_agent_name: str

    # NOTA: la info del negocio (nombre, horario, días, timezone) NO vive acá --
    # está en shared/faq.json (bloque "business"), no en .env/config.py, para
    # que editar el negocio de la demo sea tocar un solo archivo de datos.
    # Ver shared/tools.py:get_business_info().


_VALID_LLM_PROVIDERS = {"anthropic", "groq"}


def load_config() -> Config:
    """Construye Config desde el entorno. No lee secretos (esos van por require())."""
    llm_provider = _get("LLM_PROVIDER", "anthropic")
    if llm_provider not in _VALID_LLM_PROVIDERS:
        raise RuntimeError(
            f"LLM_PROVIDER inválido: '{llm_provider}'. Valores válidos: "
            f"{sorted(_VALID_LLM_PROVIDERS)}."
        )
    return Config(
        # NOTA de API drift: Sonnet 5 (y la familia 4.7/4.8) RECHAZA temperature/
        # top_p/top_k con 400. Por eso NO exponemos ni pasamos temperature al request;
        # el sampling se guía por prompting en shared/agent_brain.py.
        llm_model=_get("LLM_MODEL", "claude-sonnet-5"),
        llm_max_tokens=_get_int("LLM_MAX_TOKENS", 1024),
        llm_price_input_per_mtok=_get_float("LLM_PRICE_INPUT_PER_MTOK", 3.0),
        llm_price_output_per_mtok=_get_float("LLM_PRICE_OUTPUT_PER_MTOK", 15.0),
        llm_provider=llm_provider,
        # llama-3.3-70b-versatile: no es modelo de razonamiento (sin pausa de
        # "thinking" antes del primer token, mismo motivo por el que Claude
        # corre con thinking deshabilitado), tool-calling confiable, buen
        # español. Verificado vigente en la doc de Groq (console.groq.com/docs/models).
        groq_model=_get("GROQ_MODEL", "llama-3.3-70b-versatile"),
        # Precios de lista de llama-3.3-70b-versatile (USD/Mtok), overrideable
        # por env si se cambia GROQ_MODEL a algo con otro precio.
        groq_price_input_per_mtok=_get_float("GROQ_PRICE_INPUT_PER_MTOK", 0.59),
        groq_price_output_per_mtok=_get_float("GROQ_PRICE_OUTPUT_PER_MTOK", 0.79),
        vad_aggressiveness=_get_int("VAD_AGGRESSIVENESS", 2),
        vad_frame_ms=_get_int("VAD_FRAME_MS", 20),
        min_gap_ms=_get_float("MIN_GAP_MS", 0.0),
        max_gap_ms=_get_float("MAX_GAP_MS", 5000.0),
        twilio_tts_provider=_get("TWILIO_TTS_PROVIDER", "ElevenLabs"),
        twilio_tts_voice=_get("TWILIO_TTS_VOICE", ""),
        twilio_welcome_greeting=_get(
            "TWILIO_WELCOME_GREETING",
            "Hola, gracias por llamar. ¿En qué puedo ayudarte?",
        ),
        twilio_transcription_language=_get("TWILIO_TRANSCRIPTION_LANGUAGE", "es-MX"),
        twilio_transcription_provider=_get("TWILIO_TRANSCRIPTION_PROVIDER", "Deepgram"),
        # nova-2-general: modelo de Deepgram para idiomas no-inglés (Twilio exige
        # nombrarlo apenas transcriptionLanguage se aleja del en-US por default).
        twilio_speech_model=_get("TWILIO_SPEECH_MODEL", "nova-2-general"),
        twilio_speech_timeout=_get("TWILIO_SPEECH_TIMEOUT", "1000"),
        public_ws_host=_get("PUBLIC_WS_HOST", ""),
        livekit_agent_name=_get("LIVEKIT_AGENT_NAME", "voice-comparison-agent"),
    )


# Instancia compartida por todos los módulos.
config = load_config()
