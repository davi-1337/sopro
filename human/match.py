"""Conservative transcript catalog for two independent decodes of each recording."""

from __future__ import annotations

import json
from collections import Counter

from bench.score import distance
from human.align import PROMPTS, standard
from human.prepare import DATA, ROOT

# Variants transcribed from the recorded prompts. Codes preserve the ten deposit IDs.
VARIANTS = {
    1: [
        "Não importa quem tá certo.",
        "Mas não importa quem tá certo.",
        "Por favor, não importa quem tá certo.",
        "Aí, não importa quem está certo.",
        "Não importa que a gente está certo.",
    ],
    2: ["Você perde tempo demais na internet."],
    3: [
        "A garrafa tá lá na geladeira.",
        "A garrafa está lá na geladeira.",
        "Sim, a garrafa está lá na geladeira.",
        "Aí, a garrafa tá lá na geladeira.",
        "A garrafa tá na geladeira.",
    ],
    4: [
        "Estou me sentindo doente hoje.",
        "Estou me sentindo doente.",
        "Eu estou me sentindo muito doente hoje.",
        "Eu estou me sentindo um pouco doente hoje.",
        "Aí, eu estou me sentindo doente hoje.",
        "Eu tô me sentindo doente hoje.",
    ],
    5: [
        "Ah, eu estou um pouco atrasado.",
        "Estou um pouco atrasado.",
        "Eu tô um pouco atrasado.",
        "Eu tô um pouco atrasada.",
    ],
    6: [
        "Nos fins de semana, eu sempre ia pra casa dela.",
        "Nos fins de semana, eu sempre ia pra casa dele.",
        "Nos fins de semana, eu sempre ia para casa dele.",
        "No fim de semana, eu sempre ia na casa dele.",
        "Nos fins de semana, eu sempre ia na casa dele.",
        "Nos fins de semana, eu ia sempre na casa dele.",
        "Nos fins de semana, sempre ia pra casa dele.",
    ],
    7: [
        "De quem são essas malas aqui embaixo da mesa?",
        "De quem são essas malas debaixo da mesa?",
        "De quem são essas malas que estão aqui debaixo da mesa?",
    ],
    8: [
        "Ela volta na quarta-feira.",
        "Ah, ele volta na quarta-feira!",
        "E ele volta na quarta-feira.",
        "Aí, ele volta na quarta-feira!",
    ],
    9: [
        "Já chega! Eu vou tomar um banho e ir pra cama.",
        "Já chega! Vou tomar um banho e ir para a cama.",
        "Já chega! Vou tomar um banho e ir pra cama.",
        "Ah, já chega! Eu vou tomar um banho e ir pra cama.",
        "Já chega! Eu vou tomar um banho e eu vou pra casa.",
        "Já chega! Eu vou só tomar um banho e ir pra cama.",
    ],
    10: [
        "Você pode, por favor, arrumar a mesa?",
        "Você poderia, por favor, arrumar a mesa?",
        "Ah, você poderia, por favor, arrumar a mesa?",
    ],
}
LINES = {
    f"{i}-{j}": (i, s)
    for i in range(1, 11)
    for j, s in enumerate(PROMPTS[i] + VARIANTS[i])
}
INDEX = {standard(t): key for key, (_, t) in LINES.items()}


def annotate(a, b):
    if a["id"] != b["id"]:
        raise ValueError("Divergência nos códigos.")
    texts = [standard(r["transcript"]).replace("de baixo", "debaixo") for r in (a, b)]
    tags = [INDEX.get(t) for t in texts]
    distinct = {t for t in tags if t is not None}
    status = "rejected"
    tag = tags[1] or tags[0]
    if len(distinct) == 1 and tags[0] == tags[1]:
        status = "both"
    elif len(distinct) == 1 and a["phrase"] == b["phrase"] and distance(*texts) <= 2:
        status = "turbo" if tags[1] else "small"
    if status == "rejected":
        tag = None
    return {
        "id": a["id"],
        "line": tag,
        "verification": status,
        "phrase": a["phrase"] if a["phrase"] == b["phrase"] else None,
    }


def main():
    small, turbo = [
        [json.loads(l) for l in (DATA / (name + ".jsonl")).read_text().splitlines()]
        for name in ("small", "turbo")
    ]
    if len(small) != 377 or len(turbo) != 377:
        raise ValueError("Finalize os dois reconhecedores primeiro.")
    labels = [annotate(a, b) for a, b in zip(small, turbo, strict=True)]
    print(Counter(r["verification"] for r in labels))
    (ROOT / "references.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in labels)
    )


if __name__ == "__main__":
    main()
