"""Optional, instruction-conditioned renderer for the Mac."""

from functools import cache
from pathlib import Path

import numpy as np

from .acoustic import RATE, trim
from .emotion import classify

REPO = "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit"
REV = "1c6c0ff58c43afa8df571facde2efa077efd85e2"
CAST = {"luma": "Serena", "bento": "Ryan"}
DIRECTIONS = {
    "natural": "Speak casually and intimately, like sending a voice message to a close friend. Be understated, warm, unhurried and conversational.",
    "alegre": "Speak with genuine warmth and an audible smile. You are sharing good news with a close friend. Let the pitch rise and fall, then finish gently.",
    "calma": "Speak softly and reassuringly to one person. Slow down a little and leave room for them to breathe. Keep a relaxed, fully voiced tone.",
    "surpresa": "Sound genuinely taken aback. Give a brief pause of disbelief, let your pitch lift, then settle naturally as the thought sinks in.",
    "triste": "Speak quietly with restrained sadness, a subdued lower register and a slight hesitation. You are telling a friend something hard.",
    "empolgada": "You are bursting with excitement. Speak with bright, spontaneous energy, building momentum, then give the most important words space.",
}


@cache
def model():
    try:
        from mlx_audio.tts.utils import load_model
    except ImportError as e:
        raise ValueError("Inicie o estúdio com a opção --extra expressivo.") from e
    from huggingface_hub import snapshot_download

    folder = snapshot_download(REPO, revision=REV)
    return load_model(Path(folder))


def groups(text, limit=205):
    import re

    current = ""
    for s in re.split(r"(?<=[.!?])\s+", text):
        if len(s) > limit:
            from .text import chunks

            if current:
                yield current
            current = ""
            yield from chunks(s, limit)
        elif len(current) + len(s) + 1 > limit:
            yield current
            current = s
        else:
            current = (current + " " + s).strip()
    if current:
        yield current


def take(
    text,
    voice,
    emotion,
    speed=1.0,
    *,
    seed=None,
    speaker=None,
    direction_override=None,
    temperature=0.76,
):
    net = model()
    import mlx.core as mx

    if seed is not None:
        mx.random.seed(seed)
    tempo = (
        " Slightly faster, keeping words clear."
        if speed > 1.05
        else (" Slow down, with gentle pauses." if speed < 0.95 else "")
    )
    direction = (
        "Speak in Brazilian Portuguese, with a native Brazilian accent. "
        + DIRECTIONS[emotion]
        + tempo
    )
    if direction_override is not None:
        direction = direction_override + tempo
    result = []
    for clip in net.generate_custom_voice(
        text=text,
        speaker=speaker or CAST[voice],
        language="portuguese",
        instruct=direction,
        temperature=temperature,
        top_p=0.92,
        top_k=40,
        repetition_penalty=1.06,
        max_tokens=min(640, 65 + int(len(text) * 1.75)),
        verbose=False,
    ):
        if clip.sample_rate != RATE:
            raise ValueError("Taxa de amostragem incompatível.")
        result.append(np.array(clip.audio, dtype=np.float32).reshape(-1))
    if not result:
        raise ValueError("O modelo expressivo não gerou áudio.")
    x = np.concatenate(result)
    if not np.isfinite(x).all():
        raise ValueError("Áudio inválido.")
    return trim(x)


def directed(text, voice, emotion, speed, seed=None):
    from .direction import settings
    from .policy import FILE, SPEAKERS, action

    index = action(text, voice, emotion) if FILE.is_file() else 0
    instruction, temperature = settings(index, emotion)
    return take(
        text,
        voice,
        emotion,
        speed,
        seed=seed,
        speaker=SPEAKERS[voice],
        direction_override=instruction,
        temperature=temperature,
    )


def render(text, voice, speed, emotion):
    from .engine import join

    return join(
        (
            (
                s,
                directed(
                    s, voice, classify(s) if emotion == "auto" else emotion, speed
                ),
            )
            for s in groups(text)
        ),
        emotion,
        speed,
    )
