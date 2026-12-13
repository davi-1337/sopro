"""Compare actual rendered prosody against recordings kept out by prompt identity."""

import json
from pathlib import Path

import numpy as np

from bench.render import Baseline
from sopro.acoustic import RATE
from sopro.engine import Sopro
from train.assets import RUN, fleurs
from train.contour import acoustic_targets


def main():
    base = Baseline()
    final = Sopro("artifacts/sopro.onnx")
    z = np.load(RUN / "corpus.npz")
    refs = {
        line.split("\t")[0]: line.split("\t")[2]
        for line in fleurs()[0].read_text().splitlines()
    }
    samples = {}
    for i, key in enumerate(z["keys"]):
        idx, sex = key.split("-")
        if int(idx) % 10 or len(refs[idx]) > 210:
            continue
        if key not in samples:
            samples[key] = {
                "voice": "luma" if sex == "FEMALE" else "bento",
                "text": refs[idx],
                "target": [],
            }
        samples[key]["target"].append(z["y"][i])
    rows = []
    for key, row in samples.items():
        ref = np.mean(row["target"], axis=0)
        errors = {"key": key, "voice": row["voice"]}
        for name, model in [("base", base), ("final", final)]:
            wave = model.segment(row["text"], row["voice"], 1.0)
            pred = acoustic_targets(wave, RATE, row["text"])
            if pred is None:
                errors[name] = None
            else:
                diff = np.abs(ref - pred)
                errors[name] = {
                    "pitch": float(diff[1:].mean()),
                    "log_duration": float(diff[0]),
                }
        rows.append(errors)
        if len(rows) % 20 == 0:
            print(len(rows), len(samples), flush=True)
    valid = [r for r in rows if r["base"] and r["final"]]
    summary = {"samples": len(rows), "valid": len(valid)}
    for model in ["base", "final"]:
        summary[model] = {
            metric: float(np.mean([r[model][metric] for r in valid]))
            for metric in ["pitch", "log_duration"]
        }
    print(summary)
    Path("results/paired.json").write_text(
        json.dumps({"summary": summary, "results": rows}, indent=2)
    )


if __name__ == "__main__":
    main()
