"""Generate and score several readings of the same line in Expressivo."""

import argparse
import json
from functools import cache
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf

from bench.score import score_audio
from quality.acoustics import dynamics, pitch
from sopro.emotion import EMOTIONS, classify
from sopro.engine import RATE, ROOT, VOICES, Sopro, wav
from sopro.text import normalize
from train.policy import cost


@cache
def ranges():
    data = json.loads((ROOT / "sopro/ranges.json").read_text())
    return {
        (v, mood): np.array(x) for v, moods in data.items() for mood, x in moods.items()
    }


def select(engine, text, voice, mood, seed, count=3, first=None):
    ref = normalize(text)
    if len(ref) > 200:
        raise ValueError(
            "Use uma fala curta, de até 200 caracteres depois da normalização."
        )
    mood = classify(ref) if mood == "auto" else mood
    choices = []
    for i in range(count):
        mx.random.seed(seed + 1000 * i)
        if i == 0 and first:
            x, sr = sf.read(first, dtype="float32")
            if sr != RATE:
                raise ValueError("Taxa de amostragem inesperada.")
        else:
            x = engine.speak(text, voice, emotion=mood, mode="expressivo")
        info = {
            "voice": voice,
            "emotion": mood,
            "text": ref,
            "seed": seed + 1000 * i,
            **score_audio(x, ref),
            **pitch(x, RATE),
            **dynamics(x, RATE),
        }
        info["cost"] = float(cost(info, ranges()))
        choices.append((info, x))
    index = min(range(count), key=lambda i: choices[i][0]["cost"])
    return choices[index][1], {"choice": index, "candidates": [r for r, _ in choices]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("text")
    p.add_argument("--voice", choices=VOICES, default="luma")
    p.add_argument("--emotion", choices=(*EMOTIONS, "auto"), default="auto")
    p.add_argument("--seed", type=int, default=3100)
    p.add_argument("--count", type=int, choices=range(2, 6), default=3)
    p.add_argument("--out", type=Path, default=Path("tomada.wav"))
    args = p.parse_args()
    try:
        x, info = select(
            Sopro(), args.text, args.voice, args.emotion, args.seed, args.count
        )
    except ValueError as e:
        p.error(str(e))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(wav(x))
    for i, r in enumerate(info["candidates"]):
        print(
            "→" if i == info["choice"] else " ",
            r["seed"],
            round(r["cost"], 3),
            r["transcript"],
        )
    print(args.out)


if __name__ == "__main__":
    main()
