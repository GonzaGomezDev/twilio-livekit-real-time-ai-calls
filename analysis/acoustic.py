"""Mide el gap acústico usuario-corta / agente-arranca vía VAD. MÉTRICA DE PORTADA.

El número principal se mide desde el oído, idéntico para las dos infra: el
silencio entre "el usuario dejó de hablar" y "el agente empezó a hablar". Ese gap
es lo que la persona realmente siente y no depende de la caja negra de Twilio.

Entrada: un WAV ESTÉREO por llamada (canal 0 = usuario, canal 1 = agente),
producido por cada infra a su manera (Twilio recordingChannels=dual; LiveKit vía
analysis/stereo_from_tracks.py).

Proceso:
  - VAD por canal por separado (webrtcvad, agresividad/frame parametrizables por env).
  - Por cada turno del usuario (fin de segmento de habla en canal 0 en t_fin), se
    busca el próximo inicio de habla del agente en canal 1 (t_ini).
    gap_ms = (t_ini - t_fin) * 1000.
  - Se descartan gaps negativos o absurdos (solapamientos, barge-in) con umbral
    [MIN_GAP_MS, MAX_GAP_MS] y se loguean aparte, no en el número principal.

Salida por turno: logs/acoustic-<infra>-<call_id>.jsonl con
  {infra, call_id, turn_id, user_speech_end, agent_speech_start, gap_ms}

Uso:
    python analysis/acoustic.py --wav recordings/twilio-<id>.wav --infra twilio --call-id <id>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import webrtcvad

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shared.config import config  # noqa: E402

_LOGS_DIR = Path(__file__).resolve().parent.parent / "logs"

# webrtcvad exige PCM mono 16-bit a 8/16/32/48 kHz y frames de 10/20/30 ms.
_VAD_SR = 16000


def _resample_linear(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return x
    n_to = int(round(len(x) * sr_to / sr_from))
    if n_to <= 0:
        return np.zeros(0, dtype=np.float32)
    t_from = np.linspace(0.0, 1.0, num=len(x), endpoint=False)
    t_to = np.linspace(0.0, 1.0, num=n_to, endpoint=False)
    return np.interp(t_to, t_from, x).astype(np.float32)


def _speech_segments(mono: np.ndarray, sr: int) -> list[tuple[float, float]]:
    """Devuelve segmentos de habla [(inicio_s, fin_s), ...] usando webrtcvad."""
    x = _resample_linear(mono, sr, _VAD_SR)
    # float32 [-1,1] -> int16 PCM.
    pcm = np.clip(x, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16).tobytes()

    frame_ms = config.vad_frame_ms
    if frame_ms not in (10, 20, 30):
        frame_ms = 20
    frame_len = int(_VAD_SR * frame_ms / 1000) * 2  # *2: bytes por sample int16.

    vad = webrtcvad.Vad(config.vad_aggressiveness)

    segments: list[tuple[float, float]] = []
    in_speech = False
    seg_start = 0.0
    # Histéresis simple: cerramos un segmento tras 'hangover' frames de silencio.
    hangover_frames = max(1, int(200 / frame_ms))  # ~200 ms de silencio para cortar.
    silence_run = 0

    n_frames = len(pcm16) // frame_len
    for i in range(n_frames):
        frame = pcm16[i * frame_len : (i + 1) * frame_len]
        t = i * frame_ms / 1000.0
        try:
            voiced = vad.is_speech(frame, _VAD_SR)
        except Exception:
            voiced = False
        if voiced:
            if not in_speech:
                in_speech = True
                seg_start = t
            silence_run = 0
        else:
            if in_speech:
                silence_run += 1
                if silence_run >= hangover_frames:
                    seg_end = t - (silence_run - 1) * frame_ms / 1000.0
                    segments.append((seg_start, seg_end))
                    in_speech = False
                    silence_run = 0
    if in_speech:
        segments.append((seg_start, n_frames * frame_ms / 1000.0))
    return segments


def measure(wav_path: str, infra: str, call_id: str, log_dir: Path = _LOGS_DIR) -> list[dict]:
    """Calcula el gap por turno y escribe el JSONL. Devuelve los turnos válidos."""
    data, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    if data.shape[1] < 2:
        raise ValueError(
            f"{wav_path} no es estéreo. Se espera canal 0=usuario, canal 1=agente."
        )
    user = data[:, 0]
    agent = data[:, 1]

    user_segs = _speech_segments(user, sr)
    agent_segs = _speech_segments(agent, sr)
    agent_starts = [s for s, _ in agent_segs]

    log_dir.mkdir(parents=True, exist_ok=True)
    out_path = log_dir / f"acoustic-{infra}-{call_id}.jsonl"
    discard_path = log_dir / f"acoustic-{infra}-{call_id}.discarded.jsonl"

    valid: list[dict] = []
    turn_id = 0
    with out_path.open("w", encoding="utf-8") as fh, discard_path.open(
        "w", encoding="utf-8"
    ) as dfh:
        for _, user_end in user_segs:
            # Próximo inicio de habla del agente DESPUÉS de que el usuario cortó.
            next_start = next((s for s in agent_starts if s >= user_end), None)
            if next_start is None:
                continue
            turn_id += 1
            gap_ms = (next_start - user_end) * 1000.0
            record = {
                "infra": infra,
                "call_id": call_id,
                "turn_id": turn_id,
                "user_speech_end": round(user_end, 4),
                "agent_speech_start": round(next_start, 4),
                "gap_ms": round(gap_ms, 2),
            }
            # Descartar gaps negativos/absurdos (solapamientos, barge-in) aparte.
            if gap_ms < config.min_gap_ms or gap_ms > config.max_gap_ms:
                dfh.write(json.dumps(record, ensure_ascii=False) + "\n")
                continue
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            valid.append(record)

    print(
        f"[acoustic] {infra}/{call_id}: {len(valid)} turnos válidos -> {out_path.name} "
        f"(descartados en {discard_path.name})"
    )
    return valid


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wav", required=True, help="WAV estéreo (canal 0 usuario, canal 1 agente)")
    p.add_argument("--infra", required=True, choices=["twilio", "livekit"])
    p.add_argument("--call-id", required=True)
    args = p.parse_args()
    measure(args.wav, args.infra, args.call_id)


if __name__ == "__main__":
    main()
