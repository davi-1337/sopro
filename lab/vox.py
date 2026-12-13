"""Generate original artificial voice anchors using VoxCPM2, with no human references."""

import json
import time
from functools import cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from bench.score import score_audio
from sopro.acoustic import RATE, trim

REPO = "mlx-community/VoxCPM2-8bit"
REV = "d52725898a0675703f7f9ddc5a4d1a3cdbb99032"
ORIGIN = {
    "luma": "A Brazilian woman in her early thirties, medium pitch, intimate and conversational, with a warm slightly airy timbre. Native Brazilian Portuguese from São Paulo. Clean studio audio.",
    "bento": "A Brazilian man in his thirties, medium low pitch, resonant and warm, casual and intimate. Native Brazilian Portuguese from São Paulo. Clean studio audio.",
}
TEXTS = [
    "Eu passei na sua rua ontem e vi que a padaria da esquina já abriu de novo.",
    "Sabe aquele caderno azul que eu procurava? Adivinha onde eu achei.",
]


@cache
def model():
    import os

    from huggingface_hub import snapshot_download
    from mlx_audio.tts.utils import load_model

    folder = os.environ.get("SOPRO_VOX_DIR")
    local = Path(__file__).resolve().parent.parent / "runs/vox-model"
    if not folder and (local / "model.safetensors").exists():
        import hashlib

        with (local / "model.safetensors").open("rb") as f:
            if (
                hashlib.file_digest(f, "sha256").hexdigest()
                == "c07c59aca742fe8f53384a3da4d8a3b3fd98ddc77066dd4bd35b51e08c34a72f"
            ):
                folder = local
    return load_model(Path(folder or snapshot_download(REPO, revision=REV)))


def generate(text, direction, seed, ref=None, steps=12, cfg=2.0):
    import mlx.core as mx

    net = model()
    mx.random.seed(seed)
    audio = next(
        net.generate(
            text=text,
            instruct=direction,
            ref_audio=str(ref) if ref else None,
            warmup_patches=0,
            inference_timesteps=steps,
            cfg_value=cfg,
            max_tokens=min(550, 60 + len(text) * 2),
        )
    )
    wave = np.array(audio.audio, dtype=np.float32).reshape(-1)
    if audio.sample_rate != RATE:
        wave = resample_poly(wave, RATE, audio.sample_rate)
    if not np.isfinite(wave).all():
        raise ValueError("Nonfinite output.")
    return trim(wave) / np.float32(max(1.0, np.max(np.abs(wave)) / 0.97))


def main():
    root = Path("runs/vox")
    root.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for seed in range(11, 17):
        for v, d in ORIGIN.items():
            name = f"{v}-{seed}"
            if (root / f"{name}.json").exists():
                continue
            text = TEXTS[seed % 2]
            t = time.monotonic()
            x = generate(text, d, seed)
            runtime = time.monotonic() - t
            score = score_audio(x, text)
            score.update(seconds_generated=runtime, voice=v, seed=seed, text=text)
            print(
                round(time.monotonic() - start),
                v,
                seed,
                round(runtime, 3),
                round(score["cer"], 3),
                score["transcript"],
                flush=True,
            )
            sf.write(root / f"{name}.wav", x, RATE)
            (root / f"{name}.json").write_text(
                json.dumps(score, ensure_ascii=False, indent=2)
            )


if __name__ == "__main__":
    main()
