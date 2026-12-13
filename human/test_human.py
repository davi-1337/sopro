"""Offline unit tests for the external reference protocol."""

import json
from io import BytesIO

import numpy as np
import pytest
import soundfile as sf

from human.listen import choose, encode_pair, page, result
from human.match import LINES, annotate
from human.prepare import DATA, HOLDOUT, RATE, attributes


def test_disjoint():
    for i in range(1, 5):
        for code in ("w", "m"):
            actor = f"{code}0{i}"
            row = attributes(actor + "s14")
            assert row["actor"] == actor
            assert (row["split"] == "test") == (actor in HOLDOUT)
    with pytest.raises(ValueError):
        attributes("m15s07")


def test_align_script_variants():
    first = {"id": "w01n01", "phrase": 8, "transcript": "Ela volta na quarta-feira."}
    second = {**first, "transcript": "Ela volta na quarta feira!"}
    assert LINES[annotate(first, second)["line"]] == (8, "Ela volta na quarta-feira.")
    second["transcript"] = "Ele volta na quarta-feira."
    assert annotate(first, second)["verification"] == "rejected"
    second["transcript"] = "Olá, aqui vai uma fala de outro conjunto."
    assert annotate(first, second)["line"] is None


def test_equal_level():
    x = np.sin(np.arange(4 * RATE) * 440 * 2 * np.pi / RATE)
    a, b = encode_pair(x, x * 0.2)
    for side in (a, b):
        clip = sf.info(BytesIO(side))
        assert (
            clip.samplerate == RATE and clip.channels == 1 and clip.subtype == "PCM_16"
        )
    np.testing.assert_allclose(
        sf.read(BytesIO(a))[0], sf.read(BytesIO(b))[0], atol=1 / 32768
    )
    with pytest.raises(ValueError):
        encode_pair(x, np.zeros_like(x))


def test_classification_ui():
    html = page().decode()
    assert "Qual leitura foi gravada por uma pessoa?" in html
    assert 'value="tie"' not in html
    assert "duas leituras sintéticas" not in html
    session = {
        "trials": [{"id": "1", "presentation": {"A": "b", "B": "a"}, "vote": "A"}]
    }
    assert result({"1": {"human": "b"}}, session)["rate"] == 1
    assert result({"1": {"human": "a"}}, session)["rate"] == 0
    with pytest.raises(ValueError):
        result({"2": {"human": "a"}}, session)


@pytest.mark.skipif(
    not (DATA / "manifest.jsonl").exists(), reason="Prepare human references locally."
)
def test_catalog():
    rows = [json.loads(r) for r in (DATA / "manifest.jsonl").read_text().splitlines()]
    assert len(rows) == len({r["id"] for r in rows}) == 377
    assert all(r["text"] and 1 <= r["phrase"] <= 10 for r in rows if r["accepted"])
    reserved = choose(rows)
    assert all(
        r["actor"] in HOLDOUT and r["accepted"] and r["verification"] == "both"
        for r in reserved
    )
    assert {r["emotion"] for r in reserved} == {"alegre", "natural", "triste"}
    assert {r["voice"] for r in reserved} == {"luma", "bento"}
