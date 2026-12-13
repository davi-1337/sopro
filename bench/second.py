"""Independent checkpoint for evaluation only, never used by the search."""

import argparse
import json
from functools import cache
from pathlib import Path

from huggingface_hub import hf_hub_download

from bench import score

TURBO = "mlx-community/whisper-large-v3-turbo"
REV = "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb"


@cache
def model_path():
    for name in ("config.json", "weights.safetensors"):
        path = Path(hf_hub_download(TURBO, name, revision=REV))
    return str(path.parent)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    score.ASR = TURBO
    score.REVISION = REV
    score.model_path = model_path
    result = score.evaluate(args.folder, "test")
    print(result["summary"])
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
