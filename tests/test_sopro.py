import json
from io import BytesIO
from pathlib import Path
from threading import Thread
from urllib import error, request

import numpy as np
import pytest
import soundfile as sf
from kokoro_onnx.tokenizer import Tokenizer

from sopro.acoustic import Acoustic, trim
from sopro.engine import RATE, Sopro, join, wav
from sopro.prosody import windows
from sopro.server import create_server
from sopro.text import chunks, normalize


@pytest.mark.parametrize(
    "source,expected",
    [
        ("R$ 1,01", "um real e um centavo"),
        ("R$ 25,00", "vinte e cinco reais"),
        ("2,5%", "dois vírgula cinco por cento"),
        ("às 02:05", "às duas horas e cinco"),
        (
            "A Dra. Ana chegou às 14:30.",
            "A doutora Ana chegou às catorze horas e trinta.",
        ),
    ],
)
def test_reading(source, expected):
    assert normalize(source) == expected


def test_interjections():
    a = Acoustic.__new__(Acoustic)
    a.tokenizer = Tokenizer()
    assert "sirku" not in a.phonemes("Ô mãe, escuta!")
    assert "aɡˈud" not in a.phonemes("É!")


def test_frontend():
    s = "Agora é a hora. " + ("Ela abre a janela e respira, " * 28) + "até o amanhecer."
    parts = list(chunks(s))
    assert max(map(len, parts)) <= 210
    assert " ".join(parts) == s
    assert windows("Será?", "luma").shape == (8, 15)
    with pytest.raises(ValueError):
        list(chunks("a" * 300))


def test_waveform():
    x = np.ones(4800, np.float32)
    y = join([("Sim.", x), ("Sim!", x)])
    assert len(y) == 9600 + round(RATE * 0.186)
    assert max(y) < 1
    assert np.all(y[4800 : 4800 + round(RATE * 0.186)] == 0)
    assert sf.info(BytesIO(wav(y))).samplerate == RATE
    with pytest.raises(ValueError):
        trim(x * 0)


def test_params():
    s = Sopro.__new__(Sopro)
    for args in [
        ("",),
        ("a" * 1801,),
        ("ok", "other"),
        ("ok", "bento", float("nan")),
        ("ok", "luma", True),
    ]:
        with pytest.raises(ValueError):
            s.speak(*args)


def test_endpoint():
    class Fake:
        def speak(self, t, v, s, *args):
            return np.ones(100, np.float32) * 0.1

    with create_server(Fake(), 0) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        url = "http://127.0.0.1:" + str(server.server_port)
        try:
            assert "Sopro" in request.urlopen(url).read().decode()
            body = json.dumps({"text": "Olá!"}).encode()
            post = request.Request(
                url + "/api/speak", body, {"Content-Type": "application/json"}
            )
            assert request.urlopen(post).read()[:4] == b"RIFF"
            post.add_header("Origin", "http://example.org")
            with pytest.raises(error.HTTPError) as exc:
                request.urlopen(post)
            assert exc.value.code == 403
        finally:
            server.shutdown()


@pytest.mark.skipif(
    not Path("artifacts/sopro.onnx").is_file(), reason="Run the export first."
)
def test_release():
    s = Sopro("artifacts/sopro.onnx")
    female, male = [
        s.speak("Hoje eu trouxe flores pra você.", v) for v in ["luma", "bento"]
    ]
    assert min(map(len, [female, male])) > RATE
    assert np.isfinite(male).all() and np.isfinite(female).all()
    assert not np.array_equal(female, male)
    assert len(s.speak("Hoje eu trouxe flores pra você.", speed=1.2)) < len(female)


@pytest.mark.parametrize("limit", [165, 205])
def test_exact_length_group(limit):
    from sopro.expressive import groups

    text = "a" * (limit - 1) + "."
    assert list(groups(text, limit)) == [text]
    assert list(groups(text + " Oi!", limit)) == [text, "Oi!"]


def test_auto_pause_and_offline(monkeypatch):
    from huggingface_hub.errors import LocalEntryNotFoundError

    from sopro import emotion, semantic

    attempts = []

    def missing(text):
        attempts.append(text)
        raise LocalEntryNotFoundError("offline")

    monkeypatch.setattr(semantic, "route", missing)
    monkeypatch.setattr(
        emotion, "lexical", lambda s: "triste" if s == "Foi." else "alegre"
    )
    engine = Sopro()
    monkeypatch.setattr(engine, "segment", lambda *args: np.ones(4800, np.float32))
    audio = engine.speak("Foi. Oi!", emotion="auto")
    assert attempts == ["Foi."]
    assert len(audio) == 9600 + round(RATE * emotion.pause("Foi.", "triste"))


def test_joint_register():
    from train.emotional import centers

    acted = np.array([10.0, 2.4])
    reference = np.array([-1.7, -1.9])
    initial = centers(acted, reference, independent=True)
    calibrated = centers(acted, reference)
    assert initial[0] - initial[1] < 1.0
    assert calibrated[0] - calibrated[1] > 3.0
    assert max(abs(calibrated)) <= 2.25
    assert np.allclose(centers(acted[::-1], reference[::-1]), calibrated[::-1])


def test_bundle_integrity(tmp_path, monkeypatch):
    import hashlib

    from sopro import engine

    monkeypatch.setattr(engine, "ROOT", tmp_path)
    graph = tmp_path / "sopro.onnx"
    graph.write_bytes(b"sample")
    manifest = {"sha256": hashlib.sha256(graph.read_bytes()).hexdigest()}
    (tmp_path / "sopro.json").write_text(json.dumps(manifest))
    assert engine.resolve_model() == graph
    graph.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="difere"):
        engine.resolve_model()
    graph.unlink()
    with pytest.raises(ValueError, match="Falta"):
        engine.resolve_model()


def test_evaluation_texts_are_separate():
    from bench.contrast import HOLDOUT, TEXTS
    from bench.score import load_prompts
    from bench.score import normalize as normalize_reference

    rows = [
        json.loads(row)
        for f in ("train/utterances.jsonl", "train/affect.jsonl")
        for row in Path(f).read_text().splitlines()
    ]
    training = {normalize_reference(r["text"]) for r in rows}
    test = {normalize_reference(r["text"]) for r in load_prompts("test")}
    contrast = {normalize_reference(s) for s in TEXTS}
    held = {normalize_reference(s) for s in HOLDOUT}
    assert len(held) == 6
    assert not held.intersection(test | training | contrast)
    assert not test.intersection(training)
