"""Single-session Brazilian Portuguese text to speech."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from .acoustic import RATE, VOICES, Acoustic, trim
from .emotion import EMOTIONS, MODES, expression, interpretations, pause
from .prosody import windows
from .text import chunks, normalize

ROOT = Path(__file__).resolve().parent.parent


def resolve_model():
    from huggingface_hub import hf_hub_download

    bundled = (ROOT / "sopro.json").is_file()
    manifest = json.loads(
        (ROOT / ("sopro.json" if bundled else "release.json")).read_text()
    )
    path = ROOT / "sopro.onnx" if bundled else ROOT / "artifacts" / "sopro.onnx"
    if bundled and not path.is_file():
        raise ValueError("Falta sopro.onnx na cópia local do Hugging Face.")
    if not path.is_file():
        path = Path(
            hf_hub_download(
                manifest["repo"], "sopro.onnx", revision=manifest["revision"]
            )
        )
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != manifest["sha256"]:
            raise ValueError(
                "O modelo difere da versão publicada. Para um treino local, use --model."
            )
    return path


def wav(x):
    stream = io.BytesIO()
    sf.write(stream, x, RATE, format="WAV", subtype="PCM_16")
    return stream.getvalue()


def join(waves, emotion="natural", speed=1.0):
    previous, previous_mood = "", emotion
    parts = []
    for text, x, *mood in waves:
        if parts:
            parts.append(
                np.zeros(
                    round(RATE * pause(previous, previous_mood) / speed), np.float32
                )
            )
        parts.append(trim(x))
        previous, previous_mood = text, (mood[0] if mood else emotion)
    if not parts:
        raise ValueError("Texto vazio.")
    y = np.concatenate(parts)
    # Only reduce levels, avoiding per-sentence gain jumps and PCM saturation.
    return y / np.float32(max(1.0, np.max(np.abs(y)) / 0.97))


class Sopro:
    def __init__(self, model=None):
        self._model = None
        self.model_path = model

    @property
    def model(self):
        if self._model is not None:
            return self._model
        net = Acoustic(self.model_path or resolve_model())
        if {v.name for v in net.session.get_inputs()} != {
            "tokens",
            "speaker",
            "speed",
            "features",
            "performance",
        }:
            raise ValueError("Modelo incompatível com o Sopro.")
        self._model = net
        return net

    def segment(self, text, voice, speed, emotion="natural"):
        perf, pace = expression(voice, emotion)
        feeds = {
            "tokens": self.model.encode(text),
            "performance": perf,
            "features": windows(text, voice),
            "speaker": np.array([VOICES.index(voice)], np.int64),
            "speed": np.array([speed * pace], np.float32),
        }
        wave = self.model.session.run(["audio"], feeds)[0].reshape(-1)
        if not np.isfinite(wave).all():
            raise ValueError("Falha na síntese.")
        return wave

    def speak(self, text, voice="luma", speed=1.0, emotion="natural", mode="sopro"):
        if emotion not in (*EMOTIONS, "auto") or mode not in MODES:
            raise ValueError("Interpretação ou modelo inválido.")
        if voice not in VOICES:
            raise ValueError("Escolha luma ou bento.")
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 1800:
            raise ValueError("Digite até 1800 caracteres.")
        if type(speed) not in (float, int) or not 0.8 <= speed <= 1.2:
            raise ValueError("A velocidade deve ficar entre 0,8 e 1,2.")
        t = normalize(text)
        if len(t) > 4200:
            raise ValueError("Texto muito longo depois da leitura dos números.")
        pieces = list(chunks(t))
        if len(pieces) > 80:
            raise ValueError("Divida este texto em menos frases.")
        if mode in ("expressivo", "conversa"):
            if len(text) > 550 or len(t) > 800:
                raise ValueError("Use um texto mais curto no modo expressivo.")
            from importlib.util import find_spec

            if find_spec("mlx_audio") is None:
                raise ValueError("Instale o extra expressivo para este modo.")
            if mode == "conversa":
                from .conversation import render
            else:
                from .expressive import render

            return render(t, voice, speed, emotion)
        return join(
            (
                (s, self.segment(s, voice, speed, mood), mood)
                for s, mood in interpretations(pieces, emotion)
            ),
            speed=speed,
        )
