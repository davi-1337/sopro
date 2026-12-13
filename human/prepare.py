"""Build a local emoUERJ benchmark without writing raw recordings to the repository."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "private"
ARCHIVE = DATA / "emoUERJ.zip"
DOI = "https://doi.org/10.5281/zenodo.5427549"
URL = "https://zenodo.org/records/5427549/files/emoUERJ.zip?download=1"
SIZE = 105084861
MD5 = "7817ccc4cfba39ff85eba0b26a174af8"  # Published by Zenodo
SHA256 = "ed309d89571cf0f2eb04d4b448963f196a1d9382306a92a36ac2bd79e02dca2d"
RATE = 24000
EMOTIONS = {
    "a": ("anger", "raiva"),
    "h": ("happiness", "alegre"),
    "n": ("neutral", "natural"),
    "s": ("sadness", "triste"),
}
HOLDOUT = frozenset(["m04", "w04"])


def fetch():
    DATA.mkdir(exist_ok=True)
    if not ARCHIVE.exists():
        part = ARCHIVE.with_suffix(".part")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "4", "-C", "-", "-o", str(part), URL],
            check=True,
        )
        verify(part)
        part.replace(ARCHIVE)
    verify(ARCHIVE)


def verify(path):
    if path.stat().st_size != SIZE:
        raise ValueError("Arquivo incompleto. Verifique human/private/emoUERJ.zip.")
    for algorithm, expected in (("sha256", SHA256), ("md5", MD5)):
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, algorithm).hexdigest()
        if expected and digest != expected:
            raise ValueError(f"Falha na verificação de {algorithm} do emoUERJ.")


def attributes(key):
    if not re.fullmatch("[mw]0[1-4][ahns][0-9]{2}", key):
        raise ValueError(f"Código desconhecido no emoUERJ {key}")
    source_emotion, emotion = EMOTIONS[key[3]]
    actor = key[:3]
    return {
        "id": key,
        "actor": actor,
        "voice": "luma" if key.startswith("w") else "bento",
        "source_emotion": source_emotion,
        "emotion": emotion,
        "split": "test" if actor in HOLDOUT else "calibration",
        "source": DOI,
        "wav": f"human/private/audio/{key}.wav",
    }


def mono(raw, rate):
    x = raw.mean(axis=1, dtype=np.float64)
    x = x - x.mean()
    gcd = math.gcd(RATE, rate)
    x = resample_poly(x, RATE // gcd, rate // gcd)
    # Preserve natural pauses and relative levels in the measurement copy.
    x = x / max(1.0, np.max(np.abs(x)) / 0.999)
    return x.astype(np.float32)


def signal_metrics(x, raw):
    window = RATE // 50
    frames = x[: len(x) // window * window].reshape(-1, window)
    db = 10 * np.log10(np.maximum(1e-12, np.mean(frames**2, axis=1)))
    p10, p90 = np.quantile(db, [0.1, 0.9])
    return {
        "seconds": round(len(x) / RATE, 5),
        "clip_fraction": float(np.mean(np.abs(raw) >= 0.999)),
        "peak": float(np.max(np.abs(x))),
        "p90_db": float(p90),
        "contrast_db": float(p90 - p10),
        "active_fraction": float(np.mean(db > max(-54, p90 - 28))),
    }


def recordings(path):
    with zipfile.ZipFile(path) as archive:
        seen = set()
        for member in sorted(archive.namelist()):
            if not member.lower().endswith(".wav"):
                continue
            key = Path(member).stem.lower()
            if key in seen:
                raise ValueError(f"Código repetido {key}")
            seen.add(key)
            row = attributes(key)
            raw, sr = sf.read(
                io.BytesIO(archive.read(member)), dtype="float32", always_2d=True
            )
            x = mono(raw, sr)
            if not len(x) or not np.isfinite(x).all():
                raise ValueError(f"Áudio inválido em {member}.")
            row.update(
                member=member,
                original_rate=sr,
                channels=raw.shape[1],
                **signal_metrics(x, raw),
            )
            yield row, x
        if len(seen) != 377:
            raise ValueError(f"Número inesperado de arquivos {len(seen)}")


def write(rows):
    (DATA / "manifest.jsonl").write_text(
        "".join(
            json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows
        ),
        encoding="utf-8",
    )


def prepare():
    from human.match import LINES

    fetch()
    (DATA / "audio").mkdir(exist_ok=True)
    annotations = {
        r["id"]: r
        for r in map(
            json.loads,
            (ROOT / "references.jsonl").read_text(encoding="utf-8").splitlines(),
        )
    }
    rows = []
    for row, x in recordings(ARCHIVE):
        entry = annotations[row["id"]]
        row.update(entry)
        phrase, text = LINES.get(entry["line"], (entry["phrase"], None))
        quality = (
            row["clip_fraction"] < 0.001
            and row["contrast_db"] >= 18
            and row["p90_db"] >= -30
        )
        row.update(
            text=text,
            phrase=phrase,
            signal_ok=quality,
            accepted=quality and text is not None,
        )

        sf.write(ROOT.parent / row["wav"], x, RATE, subtype="PCM_16")
        rows.append(row)
    write(rows)
    print("Total", len(rows))
    for split in ("calibration", "test"):
        valid = [r for r in rows if r["split"] == split and r["accepted"]]
        print(
            split,
            len(valid),
            "gravações",
            round(sum(r["seconds"] for r in valid), 2),
            "s",
        )
        for voice in ("luma", "bento"):
            print(
                voice, dict(Counter(r["emotion"] for r in valid if r["voice"] == voice))
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    fetch() if args.download_only else prepare()
