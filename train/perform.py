"""Estimate compact expressive profiles from paired, instruction-conditioned readings."""

import json
import time

import numpy as np
import parselmouth
import soundfile as sf

from bench.score import score_audio
from sopro.acoustic import RATE, VOICES
from sopro.emotion import EMOTIONS
from sopro.expressive import CAST, take
from train.assets import RUN
from train.contour import acoustic_targets

TEXTS = [
    "Escuta, eu precisava te contar uma coisa.",
    "Você lembra daquele dia na varanda?",
    "Hoje, quando abri a porta, ele estava lá.",
    "Eu não sabia que você vinha.",
    "Foi bem aqui que tudo começou.",
    "A gente ainda tem tempo de voltar.",
    "Você pode ficar mais um pouquinho?",
    "A primeira coisa que pensei foi em você.",
]


def observe(x, text):
    p = (
        parselmouth.Sound(x, sampling_frequency=RATE)
        .to_pitch(time_step=0.01, pitch_floor=70, pitch_ceiling=420)
        .selected_array["frequency"]
    )
    voiced = p[p > 0]
    c = acoustic_targets(x, RATE, text)
    if c is None or len(voiced) < 70:
        return None
    t = 12.0 * np.log2(np.median(voiced))
    return [c[0], *(np.array(c[1:]) + t).tolist()]


def main():
    start = time.monotonic()
    dest = RUN / "takes"
    dest.mkdir(parents=True, exist_ok=True)
    log = RUN / "performances.jsonl"
    saved = (
        [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
    )
    data = {r["key"]: r for r in saved}
    for i, text in enumerate(TEXTS):
        for v in VOICES:
            for emotion in EMOTIONS:
                key = f"{CAST[v]}-{emotion}-{i}"
                if key in data:
                    continue
                x = take(text, v, emotion, seed=701 + i)
                sf.write(dest / (key + ".wav"), x, RATE)
                score = score_audio(x, text)
                record = {
                    "key": key,
                    "stats": observe(x, text),
                    "emotion": emotion,
                    "voice": v,
                    **score,
                }
                print(
                    round(time.monotonic() - start),
                    key,
                    score["transcript"],
                    flush=True,
                )
                with log.open("a") as f:
                    print(json.dumps(record, ensure_ascii=False), file=f)
                data[key] = record
    result = {}
    for v in VOICES:
        result[v] = {}
        for emotion in EMOTIONS[1:]:
            deltas = []
            for i in range(len(TEXTS)):
                a = data[f"{CAST[v]}-natural-{i}"]
                b = data[f"{CAST[v]}-{emotion}-{i}"]
                if a["stats"] and b["stats"] and max(a["cer"], b["cer"]) < 0.28:
                    deltas.append(np.array(b["stats"]) - a["stats"])
            if len(deltas) < 2:
                raise ValueError(f"Too few stable readings for {v}/{emotion}")
            diff = np.median(deltas, axis=0)
            # Gently smooth adjacent windows. Preserve the speaker's own register.
            pitch = np.convolve(
                np.pad(diff[1:], 1, mode="edge"), [0.2, 0.6, 0.2], "valid"
            )
            result[v][emotion] = {
                "n": len(deltas),
                "speed": float(np.exp(np.clip(-0.55 * diff[0], -0.09, 0.09))),
                "pitch": np.clip(0.58 * pitch, -2.0, 2.0).tolist(),
            }
    (RUN / "teacher.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
