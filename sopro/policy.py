"""Learned choice of direction for the optional instruction-based renderer."""

from functools import cache
from pathlib import Path

import numpy as np

from .emotion import EMOTIONS

FILE = Path(__file__).with_name("director.npz")
SPEAKERS = {"luma": "Ono_Anna", "bento": "Aiden"}


def context(text, emotion):
    affect = np.eye(len(EMOTIONS))[EMOTIONS.index(emotion)]
    n = len(text)
    return np.r_[
        1.0,
        affect,
        float(text.endswith("?")),
        float(text.endswith("!")),
        float("," in text),
        min(n, 90) / 60,
        min(len(text.split()), 16) / 10,
    ]


@cache
def checkpoint():
    with np.load(FILE) as data:
        return dict(data)


def action(text, voice, emotion):
    return int((context(text, emotion) @ checkpoint()[voice]).argmin())
