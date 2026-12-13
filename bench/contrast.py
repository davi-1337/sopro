"""Read identical words three ways and measure the resulting changes."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import mlx.core as mx

from bench.score import score_audio, summarize
from quality.acoustics import pitch, read_wav
from sopro.emotion import MODES
from sopro.engine import VOICES, Sopro, wav

TEXTS = (
    "Eu achei que você não vinha.",
    "Deixei a chave lá na casa da minha mãe.",
    "Foi ontem que eu recebi a notícia.",
    "A gente vai se encontrar de novo.",
    "Você ainda lembra daquela música?",
    "Então quer dizer que é hoje.",
)
HOLDOUT = (
    "A luz da cozinha ainda tá acesa.",
    "Olha quem eu encontrei no caminho.",
    "O pessoal da escola mandou um abraço.",
    "Você guardou as fotos daquela viagem?",
    "Acabei de falar com a minha irmã.",
    "Amanhã a gente conversa com mais tempo.",
)
MOODS = ("natural", "alegre", "triste")


def contrast(triple):
    a, b = (triple[m] for m in ("alegre", "triste"))
    return {
        "higher_st": 12 * math.log2(a["f0_median_hz"] / b["f0_median_hz"]),
        "extra_span_st": a["f0_span_st"] - b["f0_span_st"],
        "longer_pct": 100 * (a["seconds"] / b["seconds"] - 1),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=MODES)
    p.add_argument("--model", type=Path)
    p.add_argument("--holdout", action="store_true")
    p.add_argument("--independent", action="store_true")
    args = p.parse_args()
    if args.independent:
        if args.mode != "sopro":
            p.error("Independent register is available on the compact model only.")
        from sopro.emotion import profiles

        profiles().update(json.loads(Path("runs/independent.json").read_text()))
    variant = "independent" if args.independent else "contrast"
    if args.holdout:
        variant = "holdout-" + variant
    out = Path("runs") / variant / args.mode
    out.mkdir(parents=True, exist_ok=True)
    engine = Sopro(args.model)
    rows = []
    deltas = {v: [] for v in VOICES}
    for voice in VOICES:
        for i, text in enumerate(HOLDOUT if args.holdout else TEXTS):
            triple = {}
            for mood in MOODS:
                path = out / f"{voice}-{i}-{mood}.wav"
                if not path.exists():
                    # Expressivo draws from MLX. Conversa internally seeds by text, voice and mood.
                    mx.random.seed(5003 + i)
                    path.write_bytes(
                        wav(engine.speak(text, voice, 1.0, mood, args.mode))
                    )
                x, sr = read_wav(path)
                record = {
                    "text": text,
                    "voice": voice,
                    "mood": mood,
                    **pitch(x, sr),
                    **score_audio(path, text),
                }
                rows.append(record)
                triple[mood] = record
            delta = contrast(triple)
            print(voice, i, delta, flush=True)
            deltas[voice].append(delta)
    report = {
        "summary": summarize(rows),
        "alegre_minus_triste_median": {
            v: {k: median(row[k] for row in pairs) for k in pairs[0]}
            for v, pairs in deltas.items()
        },
        "rows": rows,
    }
    path = Path("results") / f"{variant}-{args.mode}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    print(report["summary"], report["alegre_minus_triste_median"])


if __name__ == "__main__":
    main()
