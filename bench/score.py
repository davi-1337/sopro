"""Local PT-BR intelligibility and signal checks for two-speaker TTS."""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from functools import cache
from importlib.metadata import version
from pathlib import Path

import numpy as np

ASR = "mlx-community/whisper-small-mlx"
REVISION = "45f3915923c7a79a5a5b5a7d909d39aeb0e5630e"
RATE = 24000
VOICES = ("luma", "bento")
PROMPTS = Path(__file__).with_name("prompts.jsonl")


def load_prompts(split: str = "dev") -> list[dict]:
    if split not in ("dev", "test"):
        raise ValueError(f"Invalid split: {split}")
    rows = [
        json.loads(line) for line in PROMPTS.read_text(encoding="utf-8").splitlines()
    ]
    return [row for row in rows if row["split"] == split]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text.casefold())
    return " ".join(re.findall(r"[^\W_]+", text))


def distance(a, b) -> int:
    """Levenshtein edit count with one dynamic programming row."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


def errors(text: str, transcript: str) -> dict:
    ref = normalize(text)
    hyp = normalize(transcript)
    if not ref:
        raise ValueError("Reference is empty after normalization.")
    words = ref.split()
    chars = ref.replace(" ", "")
    we = distance(words, hyp.split())
    ce = distance(chars, hyp.replace(" ", ""))
    return {
        "words": len(words),
        "chars": len(chars),
        "word_edits": we,
        "char_edits": ce,
        "wer": we / len(words),
        "cer": ce / len(chars),
    }


def _samples(audio, sample_rate: int) -> np.ndarray:
    if isinstance(audio, (str, Path)):
        from scipy.io import wavfile

        sample_rate, audio = wavfile.read(audio)
    if sample_rate != RATE:
        raise ValueError(f"Expected {RATE} Hz, got {sample_rate} Hz.")
    x = np.asarray(audio)
    if x.ndim != 1 or not x.size or x.dtype.kind not in "fiu":
        raise ValueError("Expected nonempty mono PCM.")
    if x.dtype.kind in "iu":
        scale = 2 ** (8 * x.itemsize - 1)
        x = x.astype(np.float64) / scale - int(x.dtype.kind == "u")
    x = x.astype(np.float32, copy=False)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite audio sample.")
    return x


def diagnostics(x: np.ndarray) -> dict:
    """Inspect native samples before resampling, any normalization or clipping."""
    amplitudes = np.abs(x)
    energy = np.square(x, dtype=np.float64)
    width = RATE // 50
    starts = np.arange(0, len(x), width)
    sizes = np.minimum(width, len(x) - starts)
    power = np.add.reduceat(energy, starts) / sizes
    quiet = power < 10 ** (-45 / 10)
    return {
        "seconds": len(x) / RATE,
        "peak": float(amplitudes.max()),
        "rms_dbfs": 10 * math.log10(max(float(energy.mean()), 1e-12)),
        "clip_fraction": float(np.mean(amplitudes >= 0.999)),
        "silence_fraction": int(sizes[quiet].sum()) / len(x),
        "dc_offset": float(x.mean(dtype=np.float64)),
    }


@cache
def model_path() -> str:
    from huggingface_hub import hf_hub_download

    path = None
    for filename in ("config.json", "weights.npz"):
        path = Path(hf_hub_download(ASR, filename, revision=REVISION))
    return str(path.parent)


def transcribe(x: np.ndarray) -> str:
    import mlx_whisper
    from scipy.signal import resample_poly

    audio = resample_poly(x, 2, 3).astype(np.float32, copy=False)
    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=model_path(),
        language="pt",
        task="transcribe",
        temperature=0.0,
        condition_on_previous_text=False,
        verbose=None,
    )
    return result["text"].strip()


def score_audio(audio, text: str, sample_rate: int = RATE) -> dict:
    """Pass a mono PCM vector or WAV path. All rates are fractions."""
    x = _samples(audio, sample_rate)
    transcript = transcribe(x)
    return {"transcript": transcript, **errors(text, transcript), **diagnostics(x)}


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("No utterances to summarize.")
    counts = {
        key: sum(r[key] for r in rows)
        for key in ("words", "chars", "word_edits", "char_edits", "seconds")
    }
    return dict(
        **counts,
        utterances=len(rows),
        wer=counts["word_edits"] / counts["words"],
        cer=counts["char_edits"] / counts["chars"],
        exact=sum(r["word_edits"] == 0 for r in rows),
        peak=max(r["peak"] for r in rows),
        near_clip_utterances=sum(r["clip_fraction"] > 0 for r in rows),
        mean_rms_dbfs=sum(r["rms_dbfs"] for r in rows) / len(rows),
        mean_silence_fraction=sum(r["silence_fraction"] for r in rows) / len(rows),
    )


def evaluate(root: Path, split: str) -> dict:
    prompts = load_prompts(split)
    paths = [(v, row, root / v / f"{row['id']}.wav") for v in VOICES for row in prompts]
    missing = [str(p) for _, _, p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} WAV files, first: {missing[0]}"
        )
    rows = [{"voice": v, **row, **score_audio(p, row["text"])} for v, row, p in paths]
    return {
        "split": split,
        "sample_rate": RATE,
        "asr": {
            "model": ASR,
            "revision": REVISION,
            "mlx_whisper": version("mlx-whisper"),
            "language": "pt",
            "temperature": 0.0,
        },
        "summary": summarize(rows),
        "voices": {v: summarize([r for r in rows if r["voice"] == v]) for v in VOICES},
        "results": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.root, args.split)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
