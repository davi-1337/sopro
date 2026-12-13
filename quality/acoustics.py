"""Descriptive measurements without language-specific thresholds."""

import math

import numpy as np
import parselmouth
import soundfile as sf
from scipy.signal import resample_poly

from quality.models import HZ


def read_wav(path):
    x, rate = sf.read(path, dtype="float32")
    if x.ndim != 1 or rate < 16000 or len(x) < rate // 2:
        raise ValueError(f"{path.name}: expected mono audio at >=16 kHz and >=0.5 s")
    if not np.all(np.isfinite(x)) or np.max(np.abs(x)) < 1e-5:
        raise ValueError(f"{path.name}: silence or non-finite audio")
    return x, rate


def downsample(x, rate):
    gcd = math.gcd(HZ, rate)
    return resample_poly(x, HZ // gcd, rate // gcd).astype(np.float32)


def span(values):
    q10, q90 = np.percentile(values, [10, 90])
    return float(q90 - q10)


def dynamics(x, rate):
    # Mean power over 10 ms blocks. Ignore incomplete blocks at the end.
    n = round(rate * 0.010)
    blocks = x[: len(x) // n * n].astype(np.float64).reshape(-1, n)
    db = 10 * np.log10(np.maximum(np.mean(blocks**2, axis=1), 1e-12))
    threshold = np.percentile(db, 95) - 32
    active = np.flatnonzero(db > threshold)
    if not len(active):
        raise ValueError("No active frames")
    starts, ends = active[0], active[-1]
    gaps = np.diff(active) - 1
    pauses = gaps[gaps >= 12]
    width = ends - starts + 1
    return {
        "loudness_span_db": span(db[active]),
        "pause_fraction": float(pauses.sum() / width),
        "internal_pauses": len(pauses),
        "max_pause_ms": float(pauses.max(initial=0) * 1000 * n / rate),
        "lead_ms": float(starts * 1000 * n / rate),
        "tail_ms": float((len(db) - ends - 1) * 1000 * n / rate),
    }


def pitch(x, rate):
    sound = parselmouth.Sound(x, sampling_frequency=rate)
    hz = sound.to_pitch(
        time_step=0.01, pitch_floor=70, pitch_ceiling=450
    ).selected_array["frequency"]
    valid = hz > 0
    if valid.sum() < 10:
        return {
            "voiced_fraction": float(valid.mean()),
            "f0_median_hz": None,
            "f0_span_st": None,
            "f0_end_shift_st": None,
            "f0_local_motion_st": None,
        }
    # A 50 ms comparison must stay inside a voiced stretch. Do not bridge pauses.
    keep = np.lib.stride_tricks.sliding_window_view(valid, 6).all(axis=1)
    st = 12 * np.log2(np.maximum(hz, 1))
    motion = np.abs(st[5:] - st[:-5])[keep]
    count = max(1, int(valid.sum() * 0.2))
    head = np.median(st[valid][:count])
    tail = np.median(st[valid][-count:])
    return {
        "voiced_fraction": float(valid.mean()),
        "f0_median_hz": float(np.median(hz[valid])),
        "f0_span_st": span(st[valid]),
        "f0_end_shift_st": float(tail - head),
        "f0_local_motion_st": float(np.median(motion)) if len(motion) else None,
    }
