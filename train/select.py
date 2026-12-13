"""Choose one bank per voice, calibrate prosody on disjoint development prompts."""

import json
import time

import numpy as np
import onnx
from safetensors.numpy import load_file

from bench.score import load_prompts
from sopro.acoustic import RATE, VOICES, Acoustic
from sopro.engine import join
from sopro.prosody import controls
from sopro.text import chunks, normalize
from train.assets import RUN, prepare
from train.contour import acoustic_targets
from train.export import export, patch
from train.style import SOURCES, quality, table

GRID = (0.0, 0.35, 0.7, 1.0)


def synth(engine, controller, bank, text, voice, strength):
    tok = engine.encode(text)
    gain, speed = controls(text, voice, controller, strength)
    return engine.decode(tok, bank[tok.size - 3], speed, gain)


def candidates(rows, voice):
    last = [r for r in rows if r["voice"] == voice and r["stage"] == 2]
    if len(last) != 9:
        raise ValueError("Run the full style search first.")
    return [r["weights"] for r in last[:3]]


def human_rows(voice):
    z = np.load(RUN / "corpus.npz")
    from train.assets import fleurs

    tsv, _ = fleurs()
    refs = {
        line.split("\t")[0]: line.split("\t")[2]
        for line in tsv.read_text().splitlines()
    }
    sex = "FEMALE" if voice == "luma" else "MALE"
    selected = []
    for i, key in enumerate(z["keys"]):
        idx, tag = key.split("-")
        if tag == sex and int(idx) % 10 == 1 and len(refs[idx]) <= 210:
            selected.append((idx, refs[idx], z["y"][i]))
    rng = np.random.default_rng(792)
    rng.shuffle(selected)
    return selected[:75]


def main():
    start = time.monotonic()
    prepare()
    onnx.save(patch(None, None, None, fused=False), RUN / "adaptive.onnx")
    engine = Acoustic(RUN / "adaptive.onnx")
    controller = load_file(RUN / "contour.safetensors")
    raw = np.load(RUN / "voices-v1.0.bin")
    archive = json.loads((RUN / "ranking.json").read_text())
    result = {}
    log = []
    for voice in VOICES:
        dev = load_prompts("dev")
        basis = np.stack([raw[k].squeeze(1) for k in SOURCES[voice]])

        def eval_dev(bank, strength, voice=voice, dev=dev):
            scores = []
            for row in dev:
                text = row["text"]
                y = join(
                    (part, synth(engine, controller, bank, part, voice, strength))
                    for part in chunks(normalize(text))
                )
                scores.append(quality(y, text, voice))
            return float(np.mean([v["loss"] for v in scores]))

        weights = candidates(archive, voice)
        losses = [eval_dev(table(basis, np.array(w)), 0.0) for w in weights]
        choice = int(np.argmin(losses))
        bank = table(basis, np.array(weights[choice]))
        print(voice, "bank losses", losses, flush=True)
        samples = human_rows(voice)
        grid = []
        for strength in GRID:
            log_d = []
            pitch = []
            dev_loss = losses[choice] if not strength else eval_dev(bank, strength)
            for idx, text, ref in samples:
                y = synth(engine, controller, bank, text, voice, strength)
                target = acoustic_targets(y, RATE, text)
                if target is None:
                    log_d.append(1.0)
                    pitch.append(8.0)
                    continue
                diff = np.abs(ref - target)
                log_d.append(float(diff[0]))
                pitch.append(float(diff[1:].mean()))
            row = {
                "voice": voice,
                "strength": strength,
                "dev_loss": dev_loss,
                "human_rows": len(pitch),
                "duration": float(np.mean(log_d)),
                "pitch": float(np.mean(pitch)),
            }
            row["loss"] = row["duration"] + 0.1 * row["pitch"] + 0.5 * dev_loss
            grid.append(row)
            log.append(row)
            (RUN / "calibration.json").write_text(json.dumps(log, indent=2))
            print(round(time.monotonic() - start), row, flush=True)
        best = min(grid, key=lambda r: r["loss"])
        result[voice] = {
            "weights": weights[choice],
            "strength": best["strength"],
            "bank_dev_losses": losses,
            "bank_rank": choice + 1,
        }
    (RUN / "selected.json").write_text(json.dumps(result, indent=2))
    export()


if __name__ == "__main__":
    main()
