"""Pair two reports and bootstrap whole prompts, keeping both voices together."""

import argparse
import json
from pathlib import Path

import numpy as np

from bench.score import VOICES, load_prompts


def _counts(report: dict) -> np.ndarray:
    prompts = load_prompts(report["split"])
    rows = {(r["voice"], r["id"]): r for r in report["results"]}
    if len(rows) != len(report["results"]) or len(rows) != len(prompts) * len(VOICES):
        raise ValueError("Incomplete or duplicate benchmark rows.")
    features = []
    for prompt in prompts:
        for voice in VOICES:
            row = rows.get((voice, prompt["id"]))
            if not row or row["text"] != prompt["text"]:
                raise ValueError(f"Reference mismatch on {voice} {prompt['id']}")
            features.append(
                [row[k] for k in ("word_edits", "char_edits", "words", "chars")]
            )
    return np.asarray(features).reshape(len(prompts), len(VOICES), 4).sum(axis=1)


def compare(before: dict, after: dict, draws: int = 10000, seed: int = 2026) -> dict:
    if any(before[k] != after[k] for k in ("split", "sample_rate", "asr")):
        raise ValueError(
            "Both reports must use the same prompts, sample rate and ASR setup."
        )
    a, b = _counts(before), _counts(after)
    if not np.array_equal(a[:, 2:], b[:, 2:]):
        raise ValueError("The reference word or character counts differ.")
    n = len(a)
    # A row represents one prompt spoken by all voices.
    pairs = np.column_stack((b[:, :2] - a[:, :2], a[:, 2:]))
    totals = pairs.sum(axis=0)
    rng = np.random.default_rng(seed)
    samples = pairs[rng.integers(n, size=(draws, n))].sum(axis=1)
    intervals = np.quantile(samples[:, :2] / samples[:, 2:], [0.025, 0.975], axis=0)
    return {
        "split": before["split"],
        "paired_prompts": n,
        "voices": list(VOICES),
        "draws": draws,
        "seed": seed,
        "after_minus_before": {
            metric: {
                "delta": float(totals[i] / totals[i + 2]),
                "percentile_95": intervals[:, i].tolist(),
            }
            for i, metric in enumerate(("wer", "cer"))
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = compare(
        json.loads(args.before.read_text(encoding="utf-8")),
        json.loads(args.after.read_text(encoding="utf-8")),
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    raw = json.dumps(report, indent=2, allow_nan=False)
    args.out.write_text(raw + "\n", encoding="utf-8")
    print(raw)


if __name__ == "__main__":
    main()
