"""Lee todos los JSONL y saca la tabla comparativa final por infra.

Combina dos fuentes:
  - Acústico (logs/acoustic-<infra>-<call_id>.jsonl): el gap usuario-corta /
    agente-arranca. Es la MÉTRICA DE PORTADA, comparable end-to-end entre las dos
    infra porque se mide desde el oído.
  - Server-side (logs/server-<infra>-<call_id>.jsonl): stages del tramo que
    controlamos. Es DIAGNÓSTICO. En Twilio solo cubre transcript->primer token
    (el STT y el TTS son internos de Twilio y no se miden acá).

Tabla final por infra:
  - p50 / p95 del gap acústico (portada, comparable).
  - p50 / p95 del server-side transcript->primer token (diagnóstico, parcial en Twilio).
  - tokens promedio (in/out) y costo estimado por llamada (precios de config).

Uso:
    python analysis/aggregate.py [--logs-dir logs] [--csv out.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shared.config import config  # noqa: E402

_LOGS_DIR = Path(__file__).resolve().parent.parent / "logs"


def _percentile(values: list[float], pct: float) -> Optional[float]:
    """Percentil por interpolación lineal. None si no hay datos."""
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    rank = pct / 100.0 * (len(xs) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(xs) - 1)
    frac = rank - lo
    return xs[lo] + (xs[hi] - xs[lo]) * frac


def _read_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def collect(logs_dir: Path) -> dict[str, dict]:
    """Agrega métricas por infra a partir de todos los JSONL del directorio."""
    # infra -> acumuladores.
    acc: dict[str, dict] = defaultdict(
        lambda: {
            "acoustic_gaps_ms": [],       # todos los gaps acústicos válidos.
            "server_ttft_ms": [],         # transcript -> primer token, por turno.
            "calls": set(),               # call_ids vistos.
            "tokens_in": [],              # por llamada (server-side, si hay usage).
            "tokens_out": [],
        }
    )

    # --- Acústico (métrica de portada) ---
    for path in logs_dir.glob("acoustic-*.jsonl"):
        if path.name.endswith(".discarded.jsonl"):
            continue  # los descartados no entran al número principal.
        for rec in _read_jsonl(path):
            infra = rec.get("infra", "?")
            acc[infra]["acoustic_gaps_ms"].append(rec["gap_ms"])
            acc[infra]["calls"].add(rec.get("call_id"))

    # --- Server-side (diagnóstico) ---
    for path in logs_dir.glob("server-*.jsonl"):
        for rec in _read_jsonl(path):
            infra = rec.get("infra", "?")
            acc[infra]["calls"].add(rec.get("call_id"))
            stages = rec.get("stages_ms", {})
            ttft = _server_ttft_ms(infra, stages)
            if ttft is not None:
                acc[infra]["server_ttft_ms"].append(ttft)
            # usage por turno (si el lado lo logueó). Ver nota en README.
            if "tokens_in" in rec:
                acc[infra]["tokens_in"].append(rec["tokens_in"])
            if "tokens_out" in rec:
                acc[infra]["tokens_out"].append(rec["tokens_out"])

    return acc


def _server_ttft_ms(infra: str, stages: dict) -> Optional[float]:
    """Extrae el tramo transcript -> primer token del diccionario de stages.

    LiveKit: user_utterance_end -> llm_first_token.
    Twilio : prompt_received -> first_token_sent.
    """
    if infra == "livekit":
        a, b = "user_utterance_end", "llm_first_token"
    else:
        a, b = "prompt_received", "first_token_sent"
    if a in stages and b in stages:
        return stages[b] - stages[a]
    return None


def _mean(values: list[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _fmt(v: Optional[float]) -> str:
    return "—" if v is None else f"{v:.1f}"


def build_rows(acc: dict[str, dict]) -> list[dict]:
    rows = []
    for infra in sorted(acc):
        a = acc[infra]
        n_calls = len([c for c in a["calls"] if c])
        avg_in = _mean(a["tokens_in"])
        avg_out = _mean(a["tokens_out"])
        # Costo estimado por llamada con precios por token de config.
        cost = None
        if avg_in is not None and avg_out is not None:
            cost = (
                avg_in / 1_000_000 * config.llm_price_input_per_mtok
                + avg_out / 1_000_000 * config.llm_price_output_per_mtok
            )
        rows.append(
            {
                "infra": infra,
                "calls": n_calls,
                "acoustic_gap_p50_ms": _percentile(a["acoustic_gaps_ms"], 50),
                "acoustic_gap_p95_ms": _percentile(a["acoustic_gaps_ms"], 95),
                "server_ttft_p50_ms": _percentile(a["server_ttft_ms"], 50),
                "server_ttft_p95_ms": _percentile(a["server_ttft_ms"], 95),
                "avg_tokens_in": avg_in,
                "avg_tokens_out": avg_out,
                "est_cost_per_call_usd": cost,
            }
        )
    return rows


def print_table(rows: list[dict]) -> None:
    print("\n=== Tabla comparativa por infra ===\n")
    print("COLUMNAS ACÚSTICAS = métrica de portada, comparable end-to-end (medida desde el oído).")
    print("COLUMNAS SERVER-SIDE = diagnóstico. CAVEAT: en Twilio NO incluye STT/TTS")
    print("                       (son internos de Twilio); solo transcript->primer token.\n")

    header = [
        "infra",
        "llamadas",
        "GAP ACÚSTICO p50 (ms)",
        "GAP ACÚSTICO p95 (ms)",
        "srv TTFT p50 (ms)",
        "srv TTFT p95 (ms)",
        "tok_in prom",
        "tok_out prom",
        "costo/llamada (USD)",
    ]
    print(" | ".join(header))
    print("-" * (len(" | ".join(header)) + 10))
    for r in rows:
        cost = r["est_cost_per_call_usd"]
        print(
            " | ".join(
                [
                    r["infra"],
                    str(r["calls"]),
                    _fmt(r["acoustic_gap_p50_ms"]),
                    _fmt(r["acoustic_gap_p95_ms"]),
                    _fmt(r["server_ttft_p50_ms"]),
                    _fmt(r["server_ttft_p95_ms"]),
                    _fmt(r["avg_tokens_in"]),
                    _fmt(r["avg_tokens_out"]),
                    "—" if cost is None else f"{cost:.5f}",
                ]
            )
        )
    print()


def write_csv(rows: list[dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    print(f"[aggregate] CSV escrito en {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--logs-dir", default=str(_LOGS_DIR))
    p.add_argument("--csv", default=None, help="ruta opcional para volcar la tabla a CSV")
    args = p.parse_args()

    acc = collect(Path(args.logs_dir))
    rows = build_rows(acc)
    print_table(rows)
    if args.csv:
        write_csv(rows, args.csv)


if __name__ == "__main__":
    main()
