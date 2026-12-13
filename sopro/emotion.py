"""Conservative text affect routing and utterance-level performance controls."""

import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

EMOTIONS = ("natural", "alegre", "calma", "surpresa", "triste", "empolgada")
MODES = ("sopro", "expressivo", "conversa")
ROOT = Path(__file__).resolve().parents[1]


def tokens(text):
    counts = Counter()
    for word in re.findall(r"\w+|[!?]", text.casefold()):
        if word in (
            "pra",
            "ele",
            "ela",
            "uma",
            "que",
            "com",
            "por",
            "esse",
            "isso",
            "mas",
            "você",
            "meu",
            "minha",
            "aqui",
            "eu",
            "como",
            "para",
            "não",
        ):
            continue
        if len(word) < 3 and word not in ("!", "?"):
            continue
        counts[word] += 1 if len(word) > 1 else 0.55
        w = "_" + word + "_"
        for i in range(len(w) - 3):
            counts["#" + w[i : i + 4]] += 0.48
    return counts


def fit(rows):
    counts = [tokens(r["text"]) for r in rows]
    freq = Counter(w for c in counts for w in c)
    keys = sorted(freq)
    idf = np.array([np.log(1 + len(rows) / (freq[k] + 1)) for k in keys])
    x = np.array([[c[k] for k in keys] for c in counts]) * idf
    x /= np.linalg.norm(x, axis=1, keepdims=True).clip(1)
    target = np.eye(len(EMOTIONS))[[EMOTIONS.index(r["emotion"]) for r in rows]]
    weights = x.T @ np.linalg.solve(x @ x.T + 0.7 * np.eye(len(x)), target)
    return {k: (idf[i], weights[i]) for i, k in enumerate(keys)}


@lru_cache
def trained():
    data = (ROOT / "train/affect.jsonl").read_text().splitlines()
    return fit([r for r in map(json.loads, data) if r["split"] == "train"])


def lexical(text):
    vocabulary = trained()
    output = np.zeros(len(EMOTIONS))
    ss = 0.0
    for k, val in tokens(text).items():
        if k not in vocabulary:
            continue
        idf, coeff = vocabulary[k]
        ss += (val * idf) ** 2
        output += val * idf * coeff
    output /= max(1.0, ss**0.5)
    i = int(output.argmax())
    if output[i] < 0.16 or output[i] - np.partition(output, -2)[-2] < 0.05:
        return "natural"
    return EMOTIONS[i]


@lru_cache
def profiles():
    return json.loads((ROOT / "sopro/performance.json").read_text())


def expression(voice, emotion):
    if emotion == "natural":
        return np.zeros((8, 1), np.float32), 1.0
    x = profiles()[voice][emotion]
    return np.array(x["pitch"], np.float32).reshape(8, 1), x["speed"]


def pause(text, emotion):
    if text.endswith("..."):
        return 0.42
    if not text.endswith((".", "!", "?")):
        return 0.105
    seconds = {".": 0.22, "?": 0.26, "!": 0.19}[text[-1]]
    if len(text) < 25:
        seconds -= 0.034
    if emotion in ("triste", "calma"):
        seconds += 0.075
    if emotion == "empolgada":
        seconds -= 0.037
    return seconds


def interpretations(parts, emotion):
    """Resolve each segment once. Reuse the offline fallback for this request."""
    from huggingface_hub.errors import LocalEntryNotFoundError

    from .semantic import route

    predict = route
    for text in parts:
        if emotion != "auto":
            yield text, emotion
            continue
        try:
            mood = predict(text)
        except LocalEntryNotFoundError:
            predict = lexical
            mood = predict(text)
        yield text, mood


def classify(text):
    return next(interpretations([text], "auto"))[1]
