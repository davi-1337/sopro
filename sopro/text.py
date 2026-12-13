"""Portuguese text front-end shared by synthesis and training."""

import re
import unicodedata

from num2words import num2words


def number(n):
    return num2words(int(n), lang="pt_BR")


def normalize(text):
    t = unicodedata.normalize("NFC", text).strip()
    t = re.sub(
        r"\b(Sra|Sr|Dra|Dr|Prof)\.",
        lambda m: {
            "sra": "senhora",
            "sr": "senhor",
            "dra": "doutora",
            "dr": "doutor",
            "prof": "professor",
        }[m[1].lower()],
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(
        r"\b([01]?\d|2[0-3]):([0-5]\d)\b",
        lambda m: (
            {1: "uma", 2: "duas"}.get(int(m[1]), number(m[1]))
            + (" hora" if int(m[1]) == 1 else " horas")
            + (" e " + number(m[2]) if int(m[2]) else "")
        ),
        t,
    )
    t = re.sub(r"(?<=\d)\.(?=\d{3}(?!\d))", "", t)
    t = re.sub(
        r"R\$\s*(\d{1,12})(?:,(\d\d))?(?!\d)",
        lambda m: (
            number(m[1])
            + (" real" if int(m[1]) == 1 else " reais")
            + (
                (" e " + number(m[2]) + (" centavo" if int(m[2]) == 1 else " centavos"))
                if int(m[2] or 0)
                else ""
            )
        ),
        t,
    )
    t = re.sub(r"(\d+),(\d+)", lambda m: m[1] + " vírgula " + " ".join(m[2]), t)
    t = re.sub(
        r"\d+",
        lambda m: number(m[0]) if len(m[0]) < 13 else " ".join(number(x) for x in m[0]),
        t,
    )
    t = (
        t.replace("%", " por cento")
        .replace("…", "...")
        .replace("—", ", ")
        .replace("–", ", ")
    )
    t = re.sub(r"\s+", " ", t).strip()
    if not re.search(r"[a-zA-ZÀ-ÿ]", t):
        raise ValueError("Digite um texto em português.")
    return t


def chunks(text, limit=210):
    """Split before phonemization. Prefer clause breaks over breaks between words."""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        while len(sentence) > limit:
            part = sentence[: limit + 1]
            split = max(part.rfind(", "), part.rfind("; "), part.rfind(": ")) + 1
            if split < limit // 3:
                split = part.rfind(" ")
            if split <= 0:
                raise ValueError("Palavra longa demais para sintetizar.")
            yield sentence[:split].strip()
            sentence = sentence[split:].strip()
        if sentence:
            yield sentence
