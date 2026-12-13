"""Exploratory emotion probe over accepted calibration clips only.

The only predictor inputs are acoustic measurements. Phrase and actor IDs
define cross-validation blocks and form a separate text-only control.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import parselmouth

from quality.acoustics import downsample, dynamics, pitch, read_wav, span

LABELS = ("natural", "alegre", "triste", "raiva")
ACTORS = {"m01", "m02", "m03", "w01", "w02", "w03"}
MANIFEST = Path("human/private/manifest.jsonl")


def features(x, rate):
    """Scale-invariant pitch, energy, timing and spectral descriptors."""
    p = pitch(x, rate)
    if any(value is None for value in p.values()):
        return None
    d = dynamics(x, rate)
    y = downsample(x, rate)
    # Keep the extractor identical across 16 and 24 kHz input files.
    frames = np.lib.stride_tricks.sliding_window_view(y, 400)[::160]
    power = np.mean(frames.astype(np.float64) ** 2, axis=1)
    active = power > np.percentile(power, 95) * 10 ** (-25 / 10)
    f = np.fft.rfftfreq(512, 1 / 16000)
    spec = np.abs(np.fft.rfft(frames[active] * np.hamming(400), n=512)) ** 2
    a = spec[:, (f >= 50) & (f < 1000)]
    b = spec[:, (f >= 1000) & (f <= 5000)]
    c = spec[:, (f >= 50) & (f < 2000)]
    e = spec[:, (f >= 2000) & (f <= 5000)]
    ratio = 10 * np.log10((1e-12 + a.sum(1)) / (1e-12 + b.sum(1)))
    peak_gap = 10 * np.log10((1e-12 + c.max(1)) / (1e-12 + e.max(1)))
    harmonic = (
        parselmouth.Sound(y, sampling_frequency=16000)
        .to_harmonicity_cc(time_step=0.01, minimum_pitch=70)
        .values.ravel()
    )
    hnr = harmonic[harmonic > -100]
    if not len(hnr):
        return None
    idx = np.flatnonzero(active)
    active_duration = (idx[-1] - idx[0] + 1) / 100
    # Pauses longer than 120 ms were measured separately on native PCM.
    return {
        "f0_level_st": float(12 * np.log2(p["f0_median_hz"] / 160)),
        "f0_span_st": p["f0_span_st"],
        "f0_end_shift_st": p["f0_end_shift_st"],
        "f0_local_motion_st": p["f0_local_motion_st"],
        "voiced_fraction": p["voiced_fraction"],
        "pause_fraction": d["pause_fraction"],
        "loudness_span_db": d["loudness_span_db"],
        "hnr_db": float(np.median(hnr)),
        "hnr_span_db": span(hnr),
        "tilt_db": float(np.median(ratio)),
        "tilt_span_db": span(ratio),
        "peak_gap_db": float(np.median(peak_gap)),
        "peak_gap_span_db": span(peak_gap),
        "energy_crests_per_s": float(
            np.count_nonzero(np.diff(active.astype(int)) == 1) / active_duration
        ),
    }


def calibration(manifest=MANIFEST):
    selected = []
    rejected = 0
    for row in map(json.loads, manifest.read_text(encoding="utf-8").splitlines()):
        if row["split"] != "calibration" or row["actor"] not in ACTORS:
            continue
        if not row["signal_ok"]:
            continue
        measured = features(*read_wav(Path(row["wav"])))
        if measured is None:
            rejected += 1
            continue
        selected.append((row, measured))
    if not selected:
        raise ValueError("Prepare human/private/manifest.jsonl first.")
    return selected, rejected


def ridge(x, y):
    """Fixed weighted ridge regression with training-only centering."""
    mu = x.mean(0)
    std = x.std(0).clip(1e-5)
    z = ((x - mu) / std).clip(-4, 4)
    onehot = np.eye(len(LABELS))[y]
    counts = onehot.sum(0)
    if not counts.min():
        raise ValueError("Training block lacks at least one class")
    weight = len(y) / (len(LABELS) * counts[y, None])
    lhs = z.T @ (weight * z) + 0.25 * len(y) * np.eye(z.shape[1])
    rhs = z.T @ (weight * (onehot - 1 / len(LABELS)))
    return {"mu": mu, "scale": std, "w": np.linalg.solve(lhs, rhs)}


def classify(x, checkpoint):
    z = ((x - checkpoint["mu"]) / checkpoint["scale"]).clip(-4, 4)
    return np.argmax(z @ checkpoint["w"], axis=-1)


def scores(y, pred):
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    np.add.at(matrix, (y, pred), 1)
    counts = matrix.sum(1)
    return {
        "confusion": matrix.tolist(),
        "n": len(y),
        "accuracy": float(np.mean(y == pred)),
        "macro_recall": float(
            np.mean(np.diag(matrix)[counts > 0] / counts[counts > 0])
        ),
    }


def folds(actors, phrases, strict):
    for actor in sorted(set(actors)):
        held = actors == actor
        if not strict:
            yield ~held, held
        else:
            for phrase in sorted(set(phrases[held])):
                test = held & (phrases == phrase)
                train = ~held & (phrases != phrase)
                yield train, test


def matrix(rows):
    metadata, acoustic = zip(*rows)
    actor = np.array([r["actor"] for r in metadata])
    phrase = np.array([r["phrase"] for r in metadata])
    y = np.array([LABELS.index(r["emotion"]) for r in metadata])
    keys = tuple(acoustic[0])
    x = np.array([[entry[k] for k in keys] for entry in acoustic])
    return actor, phrase, y, keys, x


def signal_only(rows):
    """Avoid a transcript filter that might select only the least expressive takes."""
    actor, phrase, y, keys, x = matrix(rows)
    out = np.full_like(y, -1)
    for train, test in folds(actor, phrase, False):
        out[test] = classify(x[test], ridge(x[train], y[train]))
    return scores(y, out), {
        **ridge(x, y),
        "features": np.array(keys),
        "labels": np.array(LABELS),
    }


def experiment(rows):
    actor, phrase, y, keys, x = matrix(rows)
    predictions = {
        k: np.full_like(y, -1)
        for k in ("phrase_only", "actor_out", "actor_and_phrase_out")
    }
    for strict in (False, True):
        for train, test in folds(actor, phrase, strict):
            name = "actor_and_phrase_out" if strict else "actor_out"
            predictions[name][test] = classify(x[test], ridge(x[train], y[train]))
            if strict:
                continue
            for p in set(phrase[test]):
                same = train & (phrase == p)
                counts = np.bincount(
                    y[same if same.any() else train], minlength=len(LABELS)
                )
                predictions["phrase_only"][test & (phrase == p)] = int(counts.argmax())
    if any((pred < 0).any() for pred in predictions.values()):
        raise ValueError("Incomplete coverage")
    strict_pred = predictions["actor_and_phrase_out"]
    summary = {
        "labels": LABELS,
        "features": keys,
        "split": "calibration",
        "actors": len(set(actor)),
        "phrases": len(set(phrase)),
        "n": len(y),
        "uniform_chance": 1 / len(LABELS),
        **{k: scores(y, v) for k, v in predictions.items()},
        "actor_and_phrase_out_per_actor": {
            a: scores(y[actor == a], strict_pred[actor == a])
            for a in sorted(set(actor))
        },
    }
    return summary, {
        **ridge(x, y),
        "features": np.array(keys),
        "labels": np.array(LABELS),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--weights", type=Path, help="Optional .npz for exploratory held-out inference"
    )
    args = p.parse_args()
    if args.out.suffix.lower() != ".json" or (
        args.weights and args.weights.suffix.lower() != ".npz"
    ):
        p.error("Use .json for the report and .npz for optional weights.")
    samples, rejected = calibration()
    accepted = [(r, m) for r, m in samples if r["accepted"]]
    report, _ = experiment(accepted)
    report["signal_ok_actor_out"], weights = signal_only(samples)
    report["phrase_subset"] = "accepted"
    report["checkpoint_subset"] = "signal_ok"
    report["missing_features"] = rejected
    if args.weights:
        args.weights.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.weights, **weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for name in (
        "signal_ok_actor_out",
        "phrase_only",
        "actor_out",
        "actor_and_phrase_out",
    ):
        print(name, report[name])


if __name__ == "__main__":
    main()
