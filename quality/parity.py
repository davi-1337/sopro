"""Audit the NumPy speaker front end against Kaldi, plus a DNSMOS noise sanity check.

Install torchaudio separately for this optional diagnostic. See quality/README.md.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from quality.acoustics import downsample, read_wav
from quality.models import DNS, SPEAKER, dnsmos, embedding, fbank, session


def run(paths):
    import torch
    from torchaudio.compliance.kaldi import fbank as reference_bank

    torch.set_num_threads(1)
    dns, speaker = session(DNS), session(SPEAKER)
    rows = []
    for path in paths:
        y = downsample(*read_wav(path))
        raw = reference_bank(
            torch.from_numpy(y[None] * 32768),
            num_mel_bins=80,
            frame_length=25,
            frame_shift=10,
            dither=0.0,
            sample_frequency=16000,
            window_type="hamming",
            use_energy=False,
        )
        target = (raw - raw.mean(0)).numpy()
        vector = speaker.run(["embs"], {"feats": target[None]})[0][0]
        vector /= np.linalg.norm(vector)
        new = embedding(speaker, y)
        error = abs(fbank(y) - target)
        noise = np.random.default_rng(8634).standard_normal(len(y))
        distorted = y + noise * np.sqrt(np.mean(y * y) / 10)
        distorted /= max(1.0, np.max(abs(distorted)) / 0.98)
        scores = [dnsmos(dns, x) for x in (y, distorted)]
        rows.append(
            {
                "id": path.name,
                "fbank_mae": float(error.mean()),
                "fbank_max_error": float(error.max()),
                "embedding_cosine": float(np.clip(vector @ new, -1.0, 1.0)),
                "clean_bak": scores[0]["dns_bak"],
                "noisy_bak": scores[1]["dns_bak"],
            }
        )
    if not rows:
        raise ValueError("No WAV files found")
    return {
        "clips": len(rows),
        "max_fbank_mae": max(r["fbank_mae"] for r in rows),
        "min_embedding_cosine": min(r["embedding_cosine"] for r in rows),
        "background_score_clean": float(np.mean([r["clean_bak"] for r in rows])),
        "background_score_noisy": float(np.mean([r["noisy_bak"] for r in rows])),
        "results": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    print(json.dumps(run(sorted(args.root.rglob("*.wav"))), allow_nan=False, indent=2))
