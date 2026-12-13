"""Measure synthetic counterparts on FLEURS transcripts, before training residuals."""

import json
import time
from pathlib import Path

import numpy as np

from sopro.acoustic import RATE, Acoustic
from train.assets import RUN, prepare
from train.contour import acoustic_targets


def main():
    from huggingface_hub import hf_hub_download

    from train.assets import REV

    prepare()
    path = (
        Path(
            hf_hub_download(
                "google/fleurs",
                "data/pt_br/train.tsv",
                repo_type="dataset",
                revision=REV,
            )
        )
        if not (RUN / "train.tsv").is_file()
        else RUN / "train.tsv"
    )
    model = Acoustic(RUN / "kokoro-v1.0.onnx")
    banks = np.load(RUN / "voices-v1.0.bin")
    bank = {
        s: banks[n].squeeze(1) for s, n in [("FEMALE", "pf_dora"), ("MALE", "pm_alex")]
    }
    cache = RUN / "paired.jsonl"
    known = (
        {json.loads(r)["key"] for r in cache.read_text().splitlines()}
        if cache.is_file()
        else set()
    )
    start = time.monotonic()
    for l in path.read_text().splitlines():
        idx, _, text, _, _, _, sex = l.split("\t")
        key = idx + "-" + sex
        if key in known or not 25 <= len(text) <= 250:
            continue
        tokens = model.encode(text)
        if tokens.size > 510:
            continue
        wave = model.decode(tokens, bank[sex][tokens.size - 3], 1.0)
        target = acoustic_targets(wave, RATE, text)
        with cache.open("a") as f:
            print(
                json.dumps({"key": key, "stats": target, "seconds": len(wave) / RATE}),
                file=f,
            )
        known.add(key)
        if len(known) % 25 == 0:
            print(len(known), round(time.monotonic() - start, 2), flush=True)
    print("done", len(known))


if __name__ == "__main__":
    main()
