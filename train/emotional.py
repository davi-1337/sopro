"""Fuse speaker-relative pitch deltas from acted PT-BR speech with synthetic readings."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from quality.acoustics import pitch


def centers(human, teacher, independent=False):
    """Limit the shared register and the emotion difference independently."""
    if independent:
        return 0.7 * np.clip(human, -3, 3) + 0.3 * teacher
    # Separate clipping can collapse a contrast when both readings are high.
    # Preserve the relative displacement within a conservative synthesis range.
    gap = 0.7 * np.clip(human[0] - human[1], -5, 5) + 0.3 * (teacher[0] - teacher[1])
    half = float(np.clip(gap / 2, -2.0, 2.0))
    room = 2.25 - abs(half)
    center = np.clip(0.7 * human.mean() + 0.3 * teacher.mean(), -room, room)
    return center + np.array([half, -half])


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--independent",
        action="store_true",
        help="Reproduce the initial register control",
    )
    opt = p.parse_args()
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
        moods = ("alegre", "triste")
        observed, shapes = [], []
        for mood in moods:
            shifts = []
            for i in range(1, 4):
                actor = prefix + str(i).zfill(2)
                shifts.append(
                    np.median(samples[actor, mood])
                    - np.median(samples[actor, "natural"])
                )
            observed.append(float(np.median(shifts)))
            shapes.append(np.array(data[voice][mood]["pitch"]))
        registers = centers(
            np.array(observed), np.mean(shapes, axis=1), opt.independent
        )
        for mood, human, shape, center in zip(
            moods, observed, shapes, registers, strict=True
        ):
            envelope = np.clip(shape - shape.mean() + center, -2.5, 2.5)
            data[voice][mood]["pitch"] = envelope.tolist()
            stats[voice + "_" + mood] = {
                "human_median_st": human,
                "teacher_control_st": float(shape.mean()),
                "fused_control_st": float(envelope.mean()),
            }
    print(stats)
    result = "register-independent" if opt.independent else "register"
    profile = "runs/independent.json" if opt.independent else "sopro/performance.json"
    Path(f"results/{result}.json").write_text(json.dumps(stats, indent=2))
    Path(profile).write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
