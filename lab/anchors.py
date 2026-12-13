"""Generate wholly synthetic, fixed identity anchors from model seeds."""

import time
from pathlib import Path

import soundfile as sf

from bench.score import score_audio
from lab.audition import SCRIPTS, log_trial
from lab.vox import ORIGIN, generate
from sopro.acoustic import RATE
from sopro.expressive import DIRECTIONS


def main():
    root = Path("runs/anchors")
    root.mkdir(parents=True, exist_ok=True)
    for voice, seed in (("luma", 14), ("bento", 13)):
        text = "Eu passei na sua rua ontem e vi que a padaria da esquina já abriu de novo. Tinha até fila na porta."
        x = generate(text, ORIGIN[voice], seed)
        print(voice, score_audio(x, text)["transcript"], flush=True)
        sf.write(root / (voice + ".wav"), x, RATE)
    for i, (emotion, text) in enumerate(SCRIPTS):
        for voice in ORIGIN:
            t = time.monotonic()
            seed = 881 + i
            y = generate(
                text,
                "Brazilian Portuguese. " + DIRECTIONS[emotion],
                seed,
                ref=root / (voice + ".wav"),
                steps=10,
            )
            log_trial(
                Path("runs/audition/vox"),
                voice,
                y,
                time.monotonic() - t,
                text,
                voice,
                emotion,
                voice,
                seed,
                i,
            )


if __name__ == "__main__":
    main()
