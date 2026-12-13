"""Conversational rendering with original synthetic anchors and VoxCPM2."""

import hashlib
from pathlib import Path

from .emotion import interpretations
from .expressive import DIRECTIONS, groups


def render(text, voice, speed, emotion):
    from lab.vox import generate

    from .engine import join

    anchor = Path(__file__).parent / "anchors" / (voice + ".wav")
    pace = (
        " Fast, light connected speech."
        if speed > 1.05
        else " Slow and deliberate."
        if speed < 0.95
        else ""
    )

    def generate_group(part, mood):
        direction = "Brazilian Portuguese. " + DIRECTIONS[mood] + pace
        return generate(
            part,
            direction,
            int.from_bytes(
                hashlib.sha256((voice + mood + part).encode()).digest()[:4], "big"
            ),
            ref=anchor,
            steps=10,
        )

    return join(
        (
            (s, generate_group(s, mood), mood)
            for s, mood in interpretations(groups(text, 165), emotion)
        ),
        speed=speed,
    )
