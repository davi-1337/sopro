"""Render independent test phrases on each optional backend and prepare blind pairs."""

import hashlib
import json
import time
from pathlib import Path

import soundfile as sf

from bench.score import VOICES, load_prompts
from human.listen import encode_pair
from lab.audition import SCRIPTS
from sopro.engine import Sopro, wav


def render(mode):
    import mlx.core as mx

    s = Sopro()
    out = Path("runs") / mode
    timings = []
    for voice in VOICES:
        (out / voice).mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(load_prompts("test")):
            dest = out / voice / (r["id"] + ".wav")
            if dest.exists() and dest.with_suffix(".json").exists():
                timings.append(json.loads(dest.with_suffix(".json").read_text()))
                continue
            mx.random.seed(3100 + i)
            start = time.monotonic()
            x = s.speak(r["text"], voice, emotion="natural", mode=mode)
            elapsed = time.monotonic() - start
            dest.write_bytes(wav(x))
            row = {
                "voice": voice,
                "id": r["id"],
                "seconds": len(x) / 24000,
                "elapsed": elapsed,
            }
            timings.append(row)
            print(mode, voice, i, round(elapsed, 3), flush=True)
            dest.with_suffix(".json").write_text(json.dumps(row))
    (out / "timing.json").write_text(json.dumps(timings, indent=2))


def preview():
    manifest = []
    path = Path("listening/audio")
    path.mkdir(exist_ok=True)
    key = {}
    for voice in VOICES:
        for i, (emotion, text) in enumerate(SCRIPTS[:6]):
            src = Path("runs/audition")
            speaker = "Ono_Anna" if voice == "luma" else "Aiden"
            clips = [
                sf.read(src / system / cast / f"{i}.wav")[0]
                for system, cast in [("qwen", speaker), ("vox", voice)]
            ]
            x, y = encode_pair(*clips)
            tag = hashlib.sha256(x + y).hexdigest()[:12]
            rec = {
                "id": tag,
                "voice": voice.capitalize(),
                "emotion": emotion,
                "text": text,
            }
            for side, z in zip("ab", (x, y)):
                dest = path / f"{tag}-{side}.wav"
                dest.write_bytes(z)
                rec[side] = "/" + str(dest)
            manifest.append(rec)
            key[tag] = {
                "a": "Qwen3 CustomVoice, " + speaker + ", direção inicial",
                "b": "VoxCPM2, " + voice + ", referência sintética",
            }
    Path("listening/trials.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False)
    )
    Path("listening/key.json").write_text(json.dumps(key, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "preview":
        preview()
    else:
        render(sys.argv[1])
