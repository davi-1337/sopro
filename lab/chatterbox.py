"""Local Brazilian Chatterbox V3 candidate. See lab/CHATTERBOX.md for provenance."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import threading
import time
from functools import cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
import soundfile as sf

from sopro.acoustic import RATE, VOICES
from sopro.engine import join
from sopro.text import chunks, normalize

REPO = "theoracleguy/Chatterbox-Multilingual-pt-br-MLX"
REV = "7e819419d176166101d76b9bfb2205991bdae062"
S3_REPO = "mlx-community/S3TokenizerV2"
S3_REV = "e0c9886f0e1c35ae85b1f27277416fb19fc72bec"
SHA256 = {
    REPO: {
        "config.json": "b2097a15078624f41fcdaad9fc82f7b91ab0d39771aebc1af1775b0feaafe309",
        "tokenizer.json": "69632f47220a788a52ce2661d096453c5655e9bf25289d89a8d832c46ee07dbf",
        "Cangjie5_TC.json": "7073fd9de919443ae88e0bd2449917a65fe54898a4413ed1edcc4b67f28bce8c",
        "model.safetensors": "90d6084358d2b422faca69d172510b1b9407bae148199d3a9a53bcc3b0c18421",
    },
    S3_REPO: {
        "config.json": "8591fcc0eaae8c2bbfc69cf9d439933ecdf2d58cb9be63d00ce88736c4f2aa9d",
        "model.safetensors": "928726bc1f206a613d36b8f49e297eae9c5593a21bf9b92ddfe2c23f85eb92cc",
    },
}
# These control intensity, guidance and temperature. The anchor supplies the timbre.
STYLES = {
    "natural": (0.45, 0.50, 0.75),
    "alegre": (0.58, 0.44, 0.78),
    "calma": (0.32, 0.53, 0.69),
    "surpresa": (0.64, 0.40, 0.79),
    "triste": (0.35, 0.51, 0.72),
    "empolgada": (0.68, 0.36, 0.80),
}
_LOCK = threading.RLock()


def _assets(repo: str, revision: str) -> Path:
    from huggingface_hub import hf_hub_download

    custom = os.environ.get("SOPRO_CHATTER_DIR") if repo == REPO else None
    for name, digest in SHA256[repo].items():
        path = (
            Path(custom) / name
            if custom
            else Path(hf_hub_download(repo, name, revision=revision, token=False))
        )
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Falha ao verificar {repo}/{name}.")
    return path.parent


def _correct_hift(hift):
    """Correct only the last LeakyReLU on this instance, before conv_post."""
    from mlx import nn

    # In 0.6.10 two calls pass 0.1. PyTorch uses 0.01 on the second.
    # Guard against accidental double correction if upstream decode changes.
    source = inspect.getsource(type(hift).decode)
    if (
        hift.lrelu_slope != 0.1
        or hashlib.sha256(source.encode()).hexdigest()
        != "1f75c3bb09ba85b3883130204d6db49096cf534fd56473af0181350d096cecda"
    ):
        raise RuntimeError(
            "Implementação de HiFT desconhecida. Verifique a versão de mlx-audio."
        )

    class Post(nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer

        def __call__(self, x):
            # LeakyReLU(a, LeakyReLU(b, x)) is LeakyReLU(a*b, x) for a,b > 0.
            return self.layer(nn.leaky_relu(x, negative_slope=0.1))

    hift.conv_post = Post(hift.conv_post)


@cache
def model():
    import mlx.core as mx
    from mlx_audio.tts.models.chatterbox.chatterbox import Model
    from mlx_audio.tts.models.chatterbox.config import ModelConfig

    if version("mlx-audio") != "0.6.10":
        raise RuntimeError("Este experimento requer mlx-audio==0.6.10.")
    folder = _assets(REPO, REV)
    speech = _assets(S3_REPO, S3_REV)
    conf = json.loads((folder / "config.json").read_text())
    mx.random.seed(83)
    network = Model(ModelConfig.from_dict(conf))
    network.load_weights(network.sanitize(mx.load(str(folder / "model.safetensors"))))
    # Loading these weights explicitly avoids the upstream unpinned tokenizer download.
    tok = network._s3_tokenizer
    weights = mx.load(str(speech / "model.safetensors"))
    if hasattr(tok, "sanitize"):
        weights = tok.sanitize(weights)
    tok.load_weights(list(weights.items()), strict=True)
    network._init_text_tokenizers(folder)
    _correct_hift(network.s3gen.mel2wav)
    network.eval()
    mx.eval(network.parameters(), tok.parameters())
    return network


def anchor_audio(anchor: str | Path):
    with sf.SoundFile(anchor) as file:
        if file.channels != 1 or file.samplerate != RATE or file.format != "WAV":
            raise ValueError("Use uma referência sintética WAV mono a 24 kHz.")
        if not 1.5 <= file.frames / RATE <= 10:
            raise ValueError("A referência deve durar entre 1,5 e 10 segundos.")
        x = file.read(dtype="float32")
    if not np.isfinite(x).all() or np.max(np.abs(x)) < 0.01:
        raise ValueError("A referência está vazia ou contém amostras inválidas.")
    return x


def _generate(net, conditionals, text, emotion, seed):
    import mlx.core as mx

    ex, cfg, temp = STYLES[emotion]
    mx.random.seed(seed)
    cap = min(950, 80 + len(text) * 3)
    result = next(
        net.generate(
            text=text,
            conds=conditionals,
            lang_code="pt",
            exaggeration=ex,
            cfg_weight=cfg,
            temperature=temp,
            max_new_tokens=cap,
            verbose=False,
        )
    )
    x = np.array(result.audio, dtype=np.float32).reshape(-1)
    if result.sample_rate != RATE or not np.isfinite(x).all() or not x.size:
        raise ValueError("Saída acústica inválida.")
    return x


def render(
    text: str, voice: str, emotion: str, anchor: str | Path, seed: int
) -> np.ndarray:
    """Render a synthetic reference voice at 24 kHz. No reference audio is uploaded."""
    import mlx.core as mx

    if voice not in VOICES or emotion not in ("auto", *STYLES):
        raise ValueError("Escolha uma voz e uma emoção do Sopro.")
    if not isinstance(text, str) or not 0 < len(text.strip()) <= 1800:
        raise ValueError("Digite de 1 a 1800 caracteres.")
    pieces = list(chunks(normalize(text), limit=190))
    if len(pieces) > 48:
        raise ValueError("Use um trecho menor.")
    ref = anchor_audio(anchor)
    if emotion == "auto":
        from sopro.emotion import classify

        emotion = classify(text)
    with _LOCK:
        net = model()
        mx.random.seed(seed)
        conds = net.prepare_conditionals(mx.array(ref), RATE, STYLES[emotion][0])
        return join(
            (
                (s, _generate(net, conds, s, emotion, seed + i))
                for i, s in enumerate(pieces)
            ),
            emotion,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("text")
    p.add_argument("--anchor", type=Path, required=True)
    p.add_argument("--voice", choices=VOICES, required=True)
    p.add_argument("--emotion", choices=("auto", *STYLES), default="natural")
    p.add_argument("--seed", type=int, default=701)
    p.add_argument("--out", type=Path, default=Path("runs/chatter/voz.wav"))
    a = p.parse_args()
    start = time.perf_counter()
    model()
    cold = time.perf_counter() - start
    start = time.perf_counter()
    x = render(a.text, a.voice, a.emotion, a.anchor, a.seed)
    elapsed = time.perf_counter() - start
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(a.out, x, RATE, subtype="PCM_16")
    print(
        json.dumps(
            {
                "init_s": cold,
                "synthesis_s": elapsed,
                "seconds": len(x) / RATE,
                "rtf": elapsed * RATE / len(x),
                "peak": float(np.abs(x).max()),
            }
        )
    )


if __name__ == "__main__":
    main()
