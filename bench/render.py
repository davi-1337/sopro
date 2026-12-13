"""Time synthesis in an isolated process, with no ASR loaded."""

import argparse
import json
import platform
import resource
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np

from bench.score import load_prompts
from sopro.acoustic import RATE, VOICES, Acoustic
from sopro.engine import Sopro, join, wav
from sopro.text import chunks, normalize


class Baseline:
    def __init__(self):
        from train.assets import RUN, prepare

        prepare()
        self.engine = Acoustic(RUN / "kokoro-v1.0.onnx")
        raw = np.load(RUN / "voices-v1.0.bin")
        self.banks = {
            v: raw[k].squeeze(1) for v, k in zip(VOICES, ("pf_dora", "pm_alex"))
        }

    def segment(self, text, voice, speed):
        t = self.engine.encode(text)
        return self.engine.decode(t, self.banks[voice][t.size - 3], speed)

    def speak(self, text, voice):
        return join((s, self.segment(s, voice, 1.0)) for s in chunks(normalize(text)))


def render(out, split, base, model):
    start = perf_counter()
    engine = Baseline() if base else Sopro(model)
    if not base:
        _ = engine.model
    init = perf_counter() - start
    warm = perf_counter()
    engine.speak("A cidade está acordando.", "luma")
    first = perf_counter() - warm
    times = []
    for v in VOICES:
        (out / v).mkdir(parents=True, exist_ok=True)
    for prompt in load_prompts(split):
        for voice in VOICES:
            start = perf_counter()
            x = engine.speak(prompt["text"], voice)
            elapsed = perf_counter() - start
            seconds = len(x) / RATE
            (out / voice / (prompt["id"] + ".wav")).write_bytes(wav(x))
            times.append(
                {
                    "id": prompt["id"],
                    "voice": voice,
                    "compute": elapsed,
                    "audio": seconds,
                    "rtf": elapsed / seconds,
                }
            )
    apple = platform.system() == "Darwin"
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = {
        "baseline": base,
        "split": split,
        "machine": platform.machine(),
        "chip": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        if apple
        else platform.processor(),
        "os": platform.system(),
        "python": platform.python_version(),
        "rss_mib": peak / (1024**2 if apple else 1024),
        "init_s": init,
        "first_s": first,
        "rtf": sum(r["compute"] for r in times) / sum(r["audio"] for r in times),
        "p95_rtf": float(np.percentile([r["rtf"] for r in times], 95)),
    }
    print(summary)
    (out / "timing.json").write_text(
        json.dumps({**summary, "timings": times}, indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--base", action="store_true")
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    render(args.out, args.split, args.base, args.model)
