"""Eight text windows carry position, phonetic proxies, punctuation and context."""

import itertools
import re

import numpy as np

VOWELS = "aeiouáâãàéêíóôõúü"
STRESS = "áâãéêíóôõú"


def windows(text, voice):
    s = text.casefold().strip()
    size = len(s)
    stops = np.rint(np.linspace(0, size, 9)).astype(int)
    words = re.findall(r"\w+", s)
    shared = [
        voice == "luma",
        np.log1p(size),
        len(words) / size,
        sum(map(len, words)) / max(1, len(words)),
        sum(x in VOWELS for x in s) / size,
        sum(x in ",;:" for x in s) / size,
    ]
    rows = []
    for i, (lo, hi) in enumerate(itertools.pairwise(stops)):
        w = s[lo:hi]
        n = max(1, len(w))
        rows.append(
            shared
            + [
                (i - 3.5) / 3.5,
                i == 0,
                i == 7,
                w.count(" ") / n,
                any(c in ",;:" for c in w),
                sum(c in VOWELS for c in w) / n,
                sum(c in STRESS for c in w) / n,
                sum(c in "mnrlvzbjdg" for c in w) / n,
                sum(c in "pftksçxcq" for c in w) / n,
            ]
        )
    return np.asarray(rows, np.float32)


def predict(x, w):
    h = np.tanh(((x - w["mean"]) / w["scale"]).clip(-3, 3) @ w["w0"] + w["b0"])
    pad = np.pad(h, ((1, 1), (0, 0)))
    h = h + np.tanh(
        np.concatenate([pad[i : i + 8] for i in range(3)], axis=-1) @ w["w1"] + w["b1"]
    )
    pitch = h @ w["wp"] + w["bp"]
    pace = h.mean(0) @ w["wd"] + w["bd"]
    return (pitch - pitch.mean()).flatten() * 3, float(pace.item()) * 0.2 + float(
        w["center"].item()
    )


def controls(text, voice, w, strength):
    contour, log_rate = predict(windows(text, voice), w)
    # Keep local pitch variation. The residual moves the envelope by at most 1.5 semitones.
    semitones = np.clip(contour * strength, -1.5, 1.5)
    # Use only the relative departure from a corpus mean per-character duration.
    neutral = w["center"].item()
    pace = np.exp(np.clip((neutral - log_rate) * strength, -0.07, 0.07))
    return np.exp2(semitones / 12), float(pace)
