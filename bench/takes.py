"""Compare selecting from three readings with the original first draw."""

import json
from pathlib import Path

from bench.score import VOICES, load_prompts
from lab.takes import select
from sopro.engine import Sopro, wav


def main():
    folder = Path("runs/takes-selected")
    s = Sopro()
    trials = []
    for v in VOICES:
        (folder / v).mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(load_prompts("test")):
            name = r["id"]
            dest = folder / v / (name + ".wav")
            sidecar = dest.with_suffix(".json")
            if not (dest.is_file() and sidecar.is_file()):
                x, meta = select(
                    s,
                    r["text"],
                    v,
                    "natural",
                    3100 + i,
                    first=Path("runs/expressivo") / v / dest.name,
                )
                dest.write_bytes(wav(x))
                sidecar.write_text(
                    json.dumps({"voice": v, "id": name, **meta}, ensure_ascii=False)
                )
            trials.append(json.loads(sidecar.read_text()))
            print(v, name, trials[-1]["choice"], flush=True)
    Path("results/takes.json").write_text(
        json.dumps(trials, indent=2, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
