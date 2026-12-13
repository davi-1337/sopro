"""Evaluate local mono WAVs. JSON reports contain no waveform or speaker vector."""

import json
from dataclasses import asdict
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

from quality.acoustics import downsample, dynamics, pitch, read_wav
from quality.models import DNS, SPEAKER, dnsmos, embedding, session

GROUPS = ("luma", "bento")
PROSODY = (
    "f0_span_st",
    "f0_end_shift_st",
    "f0_local_motion_st",
    "loudness_span_db",
    "pause_fraction",
    "voiced_fraction",
)
METRICS = (
    "seconds",
    "f0_median_hz",
    *PROSODY,
    "dns_sig",
    "dns_bak",
    "dns_ovrl",
    "clip_fraction",
    "lead_ms",
    "tail_ms",
    "max_pause_ms",
    "speaker_cosine",
)


def describe(values):
    if not len(values):
        return None
    lower, median, upper = np.percentile(values, [10, 50, 90])
    return {
        "n": len(values),
        "mean": float(np.mean(values)),
        "p10": float(lower),
        "median": float(median),
        "p90": float(upper),
    }


def samples(rows, key):
    return [row[key] for row in rows if row.get(key) is not None]


def summary(rows):
    stats = {
        k: describe(samples(rows, k)) for k in METRICS if any(k in r for r in rows)
    }
    return {
        "count": len(rows),
        "dns_repeat_count": sum(r.get("dns_repeated", False) for r in rows),
        "missing_pitch_count": sum(r["f0_span_st"] is None for r in rows),
        "features": stats,
    }


def distribution(rows, ref):
    """W1 in native units, without collapsing different cues into one number."""
    answer = {}
    for name in PROSODY:
        x, y = samples(rows, name), samples(ref, name)
        if x and y:
            answer[name] = {
                "synth": describe(x),
                "reference": describe(y),
                "w1": float(wasserstein_distance(x, y)),
            }
    return answer


def group(path):
    if path.parent.name.casefold() in GROUPS:
        return path.parent.name.casefold()
    return next(
        (v for v in GROUPS if path.stem.casefold().startswith((v + "-", v + "_"))),
        "ungrouped",
    )


def files(root, split, emotion):
    """Directories of WAVs or a local manifest with paths relative to launch cwd."""
    if root.is_file() and root.suffix == ".jsonl":
        for line in root.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if not row.get("accepted", True):
                continue
            if row.get("split") != split or (
                emotion is not None and row.get("emotion") != emotion
            ):
                continue
            yield row["id"], row["voice"], Path(row["wav"])
    elif root.is_file() and root.suffix.lower() == ".wav":
        yield root.name, group(root), root
    elif root.is_dir():
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() == ".wav":
                yield path.relative_to(root).as_posix(), group(path), path
    else:
        raise FileNotFoundError(f"Expected WAV, directory or JSONL manifest: {root}")


def inspect(root, split, emotion, neural=False):
    refs = list(files(root, split, emotion))
    if not refs:
        raise ValueError(f"No WAV files for requested conditions in {root}")
    if len({key for key, _, _ in refs}) != len(refs):
        raise ValueError(f"Duplicate recording IDs in {root}")
    if neural:
        dns, speaker = session(DNS), session(SPEAKER)
    rows = []
    embeddings = {}
    for key, voice, path in refs:
        x, rate = read_wav(path)
        row = {
            "id": key,
            "voice": voice,
            "sample_rate": rate,
            "seconds": len(x) / rate,
            "clip_fraction": float(np.mean(np.abs(x) >= 0.999)),
            **pitch(x, rate),
            **dynamics(x, rate),
        }
        rows.append(row)
        if neural:
            y = downsample(x, rate)
            row.update(dnsmos(dns, y))
            # Cohorts must be known synthetic voices. Pooled actors would invalidate
            # within-voice comparisons, so human reference files are never embedded.
            if voice in GROUPS:
                embeddings.setdefault(voice, []).append((row, embedding(speaker, y)))
    return rows, similarities(embeddings)


def similarities(groups):
    """For each file, mean cosine to other clips of that synthetic voice."""
    vectors = {}
    results = {}
    for voice, entries in groups.items():
        x = np.stack([v for _, v in entries]).astype(np.float64)
        vectors[voice] = x
        if len(x) == 1:
            continue
        # Avoid both a self-comparison and an N x N allocation.
        scores = np.sum(x * (x.sum(0) - x), axis=1) / (len(x) - 1)
        for (row, _), score in zip(entries, scores):
            row["speaker_cosine"] = float(np.clip(score, -1.0, 1.0))
    for a, b in combinations(sorted(vectors), 2):
        results[a + "__" + b] = float(
            np.clip(vectors[a].mean(0) @ vectors[b].mean(0), -1, 1)
        )
    return results


def report(root, reference=None, split="calibration", emotion=None, neural=True):
    root = Path(root)
    if root.suffix == ".jsonl" and neural:
        raise ValueError("Use --acoustic-only for a multi-actor input manifest.")
    if emotion and not any(
        path and Path(path).suffix == ".jsonl" for path in (root, reference)
    ):
        raise ValueError("--emotion applies to JSONL manifests only.")
    rows, cross = inspect(root, split, emotion, neural)
    groups = {
        v: [r for r in rows if r["voice"] == v]
        for v in sorted({r["voice"] for r in rows})
    }
    output = {
        "version": 1,
        "dependencies": {
            name: version(name)
            for name in (
                "numpy",
                "scipy",
                "soundfile",
                "praat-parselmouth",
                "onnxruntime",
            )
        },
        "models": {"dnsmos": asdict(DNS), "wespeaker": asdict(SPEAKER)}
        if neural
        else {},
        "count": len(rows),
        "voices": {v: summary(data) for v, data in groups.items()},
        "cross_voice_cosine": cross,
        "clips": rows,
    }
    if reference:
        ref = Path(reference)
        refs, _ = inspect(ref, split, emotion)
        output["reference"] = {
            "count": len(refs),
            "split": split if ref.suffix == ".jsonl" else None,
            "emotion": emotion if ref.suffix == ".jsonl" else None,
            "w1_by_voice": {},
        }
        for v, group_rows in groups.items():
            ref_rows = [r for r in refs if r["voice"] == v]
            if not ref_rows:
                raise ValueError(f"Missing reference group {v} in {ref}")
            output["reference"]["w1_by_voice"][v] = distribution(group_rows, ref_rows)
    return output
