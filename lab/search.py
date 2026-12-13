"""Collect counterfactual speech performances on the training split only."""

import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.score import score_audio
from quality.acoustics import dynamics, pitch
from sopro.acoustic import RATE
from sopro.direction import settings
from sopro.expressive import take

CAST = {"luma": "Ono_Anna", "bento": "Aiden"}
ROOT = Path("runs/direction")


def main():
    start = time.monotonic()
    ROOT.mkdir(exist_ok=True, parents=True)
    texts = [
        r
        for r in map(json.loads, Path("train/affect.jsonl").read_text().splitlines())
        if r["split"] == "train"
    ]
    for i, row in enumerate(texts):
        for voice, speaker in CAST.items():
            for index in range(3):
                name = f"{voice}-{i:03}-{index}"
                out = ROOT / (name + ".json")
                if out.exists():
                    continue
                text = row["text"]
                direction, temp = settings(index, row["emotion"])
                ts = time.monotonic()
                x = take(
                    text,
                    voice,
                    row["emotion"],
                    seed=22400 + i,
                    speaker=speaker,
                    direction_override=direction,
                    temperature=temp,
                )
                elapsed = time.monotonic() - ts
                y = x / np.float32(max(1.0, np.abs(x).max() / 0.97))
                sf.write(ROOT / (name + ".wav"), y, RATE)
                score = score_audio(y, text)
                record = {
                    **row,
                    "id": i,
                    "voice": voice,
                    "speaker": speaker,
                    "action": index,
                    "elapsed": elapsed,
                    **score,
                    **pitch(y, RATE),
                    **dynamics(y, RATE),
                }
                out.write_text(json.dumps(record, ensure_ascii=False, indent=2))
        print(round(time.monotonic() - start), i + 1, len(texts), flush=True)


if __name__ == "__main__":
    main()
