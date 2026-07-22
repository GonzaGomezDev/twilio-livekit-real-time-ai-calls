"""Combina los dos tracks mono de LiveKit en un WAV estéreo usuario/agente.

LiveKit graba (vía track egress) el track del participante SIP (usuario) y el
track publicado por el agente en archivos separados. Este script los combina en un
único WAV estéreo con el MISMO denominador común que Twilio:

    canal 0 = usuario (llamante)
    canal 1 = agente

Salida: recordings/livekit-<call_id>.wav

Uso:
    python analysis/stereo_from_tracks.py \
        --user  path/al/track_usuario.wav \
        --agent path/al/track_agente.wav \
        --call-id <id>

Requiere numpy y soundfile (leen WAV/OGG/FLAC).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

_RECORDINGS_DIR = Path(__file__).resolve().parent.parent / "recordings"


def _load_mono(path: str) -> tuple[np.ndarray, int]:
    """Carga un archivo de audio como float32 mono. Devuelve (samples, sample_rate)."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)  # promedia canales si viniera estéreo.
    return mono, sr


def _resample_linear(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Resampleo lineal simple (suficiente para detección de habla por VAD)."""
    if sr_from == sr_to:
        return x
    n_to = int(round(len(x) * sr_to / sr_from))
    if n_to <= 0:
        return np.zeros(0, dtype=np.float32)
    t_from = np.linspace(0.0, 1.0, num=len(x), endpoint=False)
    t_to = np.linspace(0.0, 1.0, num=n_to, endpoint=False)
    return np.interp(t_to, t_from, x).astype(np.float32)


def combine(user_path: str, agent_path: str, call_id: str, out_dir: Path = _RECORDINGS_DIR) -> Path:
    """Combina los dos tracks en un WAV estéreo canal 0=usuario / canal 1=agente."""
    user, sr_user = _load_mono(user_path)
    agent, sr_agent = _load_mono(agent_path)

    # Unificamos el sample rate al mayor de los dos.
    target_sr = max(sr_user, sr_agent)
    user = _resample_linear(user, sr_user, target_sr)
    agent = _resample_linear(agent, sr_agent, target_sr)

    # Alineamos longitudes con padding de silencio (asumimos t=0 común: ambos
    # tracks arrancan cuando se conecta la llamada).
    n = max(len(user), len(agent))
    user = np.pad(user, (0, n - len(user)))
    agent = np.pad(agent, (0, n - len(agent)))

    stereo = np.stack([user, agent], axis=1)  # (n, 2): col 0 usuario, col 1 agente.

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"livekit-{call_id}.wav"
    sf.write(str(out_path), stereo, target_sr, subtype="PCM_16")
    print(f"[stereo] escrito {out_path} ({n} samples @ {target_sr} Hz)")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--user", required=True, help="track mono del usuario (participante SIP)")
    p.add_argument("--agent", required=True, help="track mono del agente")
    p.add_argument("--call-id", required=True, help="id de la llamada (nombre del room)")
    args = p.parse_args()
    combine(args.user, args.agent, args.call_id)


if __name__ == "__main__":
    main()
