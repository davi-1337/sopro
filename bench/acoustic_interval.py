"""Paired bootstrap over FLEURS text IDs, preserving all groups of each text."""

import json
from pathlib import Path

import numpy as np


def analyze(rows, seed=2026, draws=10_000):
    valid = [r for r in rows if r["base"] is not None and r["final"] is not None]
    keys = [r["key"].split("-")[0] for r in valid]
    ids, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    sample = rng.integers(0, len(ids), size=(draws, len(ids)))
    totals = counts[sample].sum(axis=1)
    result = {"text_ids": len(ids), "groups": len(valid), "seed": seed, "draws": draws}
    for metric in ("pitch", "log_duration"):
        before = np.array([r["base"][metric] for r in valid])
        after = np.array([r["final"][metric] for r in valid])
        delta = after - before
        grouped = np.bincount(inv, weights=delta)
        boot = grouped[sample].sum(axis=1) / totals
        result[metric] = {
            "delta": float(delta.mean()),
            "percentile_95": np.percentile(boot, [2.5, 97.5]).tolist(),
            "relative_reduction": float(1 - after.mean() / before.mean()),
        }
    return result


if __name__ == "__main__":
    report = json.loads(Path("results/paired.json").read_text())
    out = analyze(report["results"])
    print(out)
    Path("results/paired-interval.json").write_text(json.dumps(out, indent=2) + "\n")
