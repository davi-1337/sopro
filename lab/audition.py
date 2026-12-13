"""Conversational development reads for cross-model cast selection."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.score import score_audio
from sopro.acoustic import RATE
from sopro.expressive import DIRECTIONS, take

SCRIPTS = [
    ("natural", "Ah, eu ia te ligar agora. Você já tá saindo?"),
    ("alegre", "Olha só quem apareceu! Vem cá, me dá um abraço."),
    ("calma", "Ei, tá tudo bem. Pode falar, eu tô aqui."),
    ("surpresa", "Pera aí. Você fez isso tudo hoje de manhã?"),
    ("triste", "Eu ia guardar um pedaço pra ela. Esqueci que ela não vem mais."),
    ("empolgada", "Passou! Caramba, a gente passou na primeira tentativa!"),
    ("natural", "Eu peguei a chave, tranquei a porta e deixei o celular lá dentro."),
    ("natural", "Se der, traz dois pães de queijo pra gente dividir no caminho."),
]
ROLES = {"luma": ["Serena", "Vivian", "Ono_Anna"], "bento": ["Ryan", "Aiden", "Eric"]}


def log_trial(root, name, x, elapsed, text, voice, emotion, speaker, seed, index):
    score = score_audio(x, text)
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    meta = {
        "voice": voice,
        "emotion": emotion,
        "speaker": speaker,
        "seed": seed,
        "id": index,
        "text": text,
        "elapsed": elapsed,
        "rtf": elapsed / score["seconds"],
        **score,
    }
    sf.write(path / f"{index}.wav", x, RATE)
    (path / f"{index}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(
        name,
        index,
        round(elapsed, 2),
        round(score["cer"], 2),
        score["transcript"],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--system", choices=("qwen", "vox"), required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--seed", type=int, default=881)
    args = p.parse_args()
    root = Path("runs/audition") / args.system
    for speaker_i in range(3 if args.system == "qwen" else 1):
        for voice, cast in ROLES.items():
            for i, (emotion, text) in enumerate(SCRIPTS):
                seed = args.seed + i
                speaker = cast[speaker_i] if args.system == "qwen" else voice
                if (root / speaker / f"{i}.json").exists():
                    continue
                t = time.monotonic()
                if args.system == "qwen":
                    x = take(text, voice, emotion, seed=seed, speaker=speaker)
                else:
                    from lab.vox import generate

                    x = generate(
                        text,
                        "Brazilian Portuguese. " + DIRECTIONS[emotion],
                        seed,
                        ref=args.reference / (voice + ".wav"),
                    )
                elapsed = time.monotonic() - t
                log_trial(
                    root, speaker, x, elapsed, text, voice, emotion, speaker, seed, i
                )
    for folder in sorted(root.iterdir()):
        records = [json.loads(p.read_text()) for p in folder.glob("*.json")]
        print(
            folder.name,
            {
                k: round(float(np.mean([r[k] for r in records])), 4)
                for k in ("cer", "wer", "rtf", "silence_fraction")
            },
        )


if __name__ == "__main__":
    main()
