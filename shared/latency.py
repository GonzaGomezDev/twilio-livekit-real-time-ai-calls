"""Logger de etapas server-side -> JSONL con timestamps por stage.

Esta es la instrumentación del tramo que SÍ controlamos, por turno de conversación.
Es diagnóstico secundario: la métrica de portada es el gap acústico (analysis/).
Caveat importante: en Twilio, el STT y el TTS ocurren dentro de la caja negra de
Twilio, así que server-side solo cubre transcript -> texto de respuesta.

Cada turno escribe UNA línea JSON a logs/server-<infra>-<call_id>.jsonl con:
  - infra, call_id, turn_id
  - epoch: time.time() del primer mark (para correlacionar con las grabaciones)
  - stages: {nombre_stage: delta_ms_relativo_al_primer_mark}

Se usa time.monotonic() para los deltas (inmune a saltos del reloj) y time.time()
para el epoch de correlación.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional

# Directorio de salida por defecto: <repo>/voice-agent-comparison/logs
_DEFAULT_LOG_DIR = Path(__file__).resolve().parent.parent / "logs"


class TurnTimer:
    """Acumula marcas de tiempo de un turno y las vuelca a JSONL al hacer flush().

    Uso típico:
        t = TurnTimer("twilio", call_id, turn_id)
        t.mark("prompt_received")
        ...
        t.mark("first_token_sent")
        ...
        t.mark("last_token_sent")
        t.flush()
    """

    def __init__(
        self,
        infra: str,
        call_id: str,
        turn_id: int,
        log_dir: Optional[os.PathLike | str] = None,
    ) -> None:
        self.infra = infra
        self.call_id = call_id
        self.turn_id = turn_id
        self._log_dir = Path(log_dir) if log_dir else _DEFAULT_LOG_DIR
        self._stages: dict[str, float] = {}  # nombre -> time.monotonic()
        self._epoch: Optional[float] = None  # time.time() del primer mark
        self._t0: Optional[float] = None     # monotonic del primer mark
        self._tokens_in: Optional[int] = None
        self._tokens_out: Optional[int] = None
        self._cache_creation_tokens: Optional[int] = None
        self._cache_read_tokens: Optional[int] = None

    def set_usage(
        self,
        tokens_in: int,
        tokens_out: int,
        cache_creation_tokens: int = 0,
        cache_read_tokens: int = 0,
    ) -> None:
        """Adjunta el usage del LLM del turno, para el costo estimado (aggregate).

        cache_creation_tokens / cache_read_tokens exponen el hit del prompt
        cache (shared/agent_brain.py, cache_control en el system prompt+tools):
        cache_read_tokens > 0 confirma que el turno pegó en cache (prefill más
        rápido); cache_creation_tokens > 0 marca el turno que escribió el cache
        (típicamente el turno 1 de la llamada, más lento por eso).
        """
        self._tokens_in = tokens_in
        self._tokens_out = tokens_out
        self._cache_creation_tokens = cache_creation_tokens
        self._cache_read_tokens = cache_read_tokens

    def mark(self, stage: str) -> None:
        """Registra el instante de un stage. El primer mark fija el t0 del turno."""
        now = time.monotonic()
        if self._t0 is None:
            self._t0 = now
            self._epoch = time.time()
        # Si un stage se marca dos veces, se conserva el primero (p.ej. first_token).
        self._stages.setdefault(stage, now)

    def _deltas_ms(self) -> dict[str, float]:
        if self._t0 is None:
            return {}
        return {
            stage: round((ts - self._t0) * 1000.0, 3)
            for stage, ts in self._stages.items()
        }

    def flush(self) -> None:
        """Escribe la línea JSONL del turno. No falla si no hubo ningún mark."""
        if self._t0 is None:
            return
        self._log_dir.mkdir(parents=True, exist_ok=True)
        path = self._log_dir / f"server-{self.infra}-{self.call_id}.jsonl"
        record = {
            "infra": self.infra,
            "call_id": self.call_id,
            "turn_id": self.turn_id,
            "epoch": self._epoch,
            "stages_ms": self._deltas_ms(),
        }
        if self._tokens_in is not None:
            record["tokens_in"] = self._tokens_in
        if self._tokens_out is not None:
            record["tokens_out"] = self._tokens_out
        if self._cache_creation_tokens is not None:
            record["cache_creation_tokens"] = self._cache_creation_tokens
        if self._cache_read_tokens is not None:
            record["cache_read_tokens"] = self._cache_read_tokens
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
