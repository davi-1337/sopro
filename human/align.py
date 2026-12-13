"""Audit phrase matching with two pinned recognizers. Optional, results stored locally."""

import argparse
import json
import unicodedata

from bench.score import distance, model_path, normalize
from bench.second import model_path as turbo_path
from human.prepare import ARCHIVE, DATA, fetch, recordings

# Order follows the emoUERJ deposit. See README.md for attribution and changes.
PROMPTS = {
    1: ["Não importa quem está certo."],
    2: ["Você perde tempo demais com a internet."],
    3: ["A garrafa está na geladeira."],
    4: ["Eu estou me sentindo doente hoje."],
    5: ["Eu estou um pouco atrasado.", "Eu estou um pouco atrasada."],
    6: [
        "Nos fins de semana, eu sempre ia para a casa dele.",
        "Nos fins de semana, eu sempre ia para a casa dela.",
    ],
    7: ["De quem são essas malas que estão debaixo da mesa?"],
    8: ["Ele volta na quarta-feira."],
    9: ["Já chega! Eu vou tomar um banho e ir para a cama."],
    10: ["Você poderia arrumar a mesa, por favor?"],
}


def standard(s):
    return unicodedata.normalize("NFD", normalize(s)).encode("ascii", "ignore").decode()


def closest(s):
    query = standard(s)
    return min(
        (distance(query, standard(t)) / len(standard(t)), i, t)
        for i, phrases in PROMPTS.items()
        for t in phrases
    )


def transcribe(big=False):
    import mlx_whisper
    from scipy.signal import resample_poly

    fetch()
    path = turbo_path() if big else model_path()
    log = DATA / ("turbo.jsonl" if big else "small.jsonl")
    seen = (
        {r["id"] for r in map(json.loads, log.read_text().splitlines())}
        if log.exists()
        else set()
    )
    for row, x in recordings(ARCHIVE):
        if row["id"] in seen:
            continue
        audio = resample_poly(x, 2, 3)
        hyp = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=path,
            language="pt",
            task="transcribe",
            temperature=0.0,
            condition_on_previous_text=False,
            verbose=None,
        )["text"].strip()
        diff, phrase, text = closest(hyp)
        data = dict(**row, transcript=hyp, phrase=phrase, text=text, diff=diff)
        with log.open("a", encoding="utf-8") as f:
            print(json.dumps(data, ensure_ascii=False, allow_nan=False), file=f)
        seen.add(row["id"])
        if len(seen) % 25 == 0:
            print(len(seen), row["id"], hyp, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turbo", action="store_true")
    transcribe(parser.parse_args().turbo)
