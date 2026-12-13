"""Fuse speaker-relative pitch deltas from acted PT-BR speech with synthetic readings."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from quality.acoustics import pitch


def main():
    data = json.loads(Path("runs/teacher.json").read_text())
    samples = defaultdict(list)
    for row in map(
        json.loads, Path("human/private/manifest.jsonl").read_text().splitlines()
    ):
        if (
            row["split"] != "calibration"
            or not row["signal_ok"]
            or row["actor"][-1] not in "123"
        ):
            continue
        x, sr = sf.read(row["wav"])
        f0 = pitch(x, sr)["f0_median_hz"]
        if f0:
            samples[(row["actor"], row["emotion"])].append(12 * np.log2(f0))
    stats = {}
    for voice, prefix in [("luma", "w"), ("bento", "m")]:
        for mood in ("alegre", "triste"):
            shifts = []
            for i in range(1, 4):
                actor = prefix + str(i).zfill(2)
                shifts.append(
                    np.median(samples[actor, mood])
                    - np.median(samples[actor, "natural"])
                )
            human = float(np.median(shifts))
            shape = np.array(data[voice][mood]["pitch"])
            # Only relative register transfers. Constrain extreme acted excursions.
            prior = np.clip(human, -3.0, 3.0)
            center = 0.7 * prior + 0.3 * shape.mean()
            envelope = np.clip(shape - shape.mean() + center, -2.5, 2.5)
            data[voice][mood]["pitch"] = envelope.tolist()
            stats[voice + "_" + mood] = {
                "human_median_st": human,
                "teacher_control_st": float(shape.mean()),
                "fused_control_st": float(envelope.mean()),
            }
    print(stats)
    Path("results/register.json").write_text(json.dumps(stats, indent=2))
    Path("sopro/performance.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
