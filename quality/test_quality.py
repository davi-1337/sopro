"""Offline tests, with an extra integration check when both pinned weights are present."""

import json

import numpy as np
import pytest
import soundfile as sf

from quality.acoustics import downsample, dynamics, pitch, read_wav
from quality.emotion import LABELS, calibration, experiment, features, folds
from quality.models import CACHE, DNS, SPEAKER, dnsmos, fbank
from quality.report import distribution, report, similarities


def tone(seconds=2.0, rate=24000, frequency=185.0):
    frames = int(seconds * rate)
    t = np.arange(frames) / rate
    return (0.4 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)


def write(path, x, rate=24000):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, x, rate)


def test_fbank_and_input():
    x = tone()
    y = downsample(x, 24000)
    assert len(y) == 32000
    mat = fbank(y)
    assert mat.shape == (198, 80)
    assert abs(mat.mean(axis=0)).max() < 1e-4


def test_invalid_signals(tmp_path):
    path = tmp_path / "bad.wav"
    for x, rate in [
        (tone(0.3), 24000),
        (tone(), 8000),
        (np.zeros(18000), 24000),
        (np.ones((14000, 2)), 24000),
    ]:
        write(path, x, rate)
        with pytest.raises(ValueError):
            read_wav(path)


def test_pitch_and_pauses():
    x = tone()
    assert abs(pitch(x, 24000)["f0_median_hz"] - 185) < 1
    assert pitch(x, 24000)["f0_span_st"] < 0.1
    y = np.r_[np.zeros(2400), x, np.zeros(4800), x, np.zeros(1200)]
    stats = dynamics(y, 24000)
    assert stats["lead_ms"] == 100
    assert stats["tail_ms"] == 50
    assert stats["internal_pauses"] == 1
    assert stats["max_pause_ms"] == 200
    assert stats["pause_fraction"] == pytest.approx(0.2 / 4.2)


def test_repetition_and_score():
    class Fake:
        def run(self, outputs, feeds):
            assert feeds["input_1"].shape == (1, 144160)
            return [np.array([[3, 3, 3]])]

    for length in (1.0, 5.0, 9.01, 20.0):
        result = dnsmos(Fake(), tone(length, 16000))
        assert result["dns_repeated"] == (length < 9.01)
        assert result["dns_sig"] == pytest.approx(
            -0.08397278 * 9 + 1.22083953 * 3 + 0.0052439
        )
    with pytest.raises(ValueError):
        dnsmos(Fake(), np.array([]))


def test_cosine_excludes_self():
    a, b, c = {}, {}, {}
    scores = similarities(
        {
            "bento": [(a, np.array([1.0, 0.0])), (b, np.array([0.0, 1.0]))],
            "luma": [(c, np.array([1.0, 0.0]))],
        }
    )
    assert a["speaker_cosine"] == b["speaker_cosine"] == 0
    assert "speaker_cosine" not in c
    assert scores["bento__luma"] == 0.5


def test_manifest_filters_and_reference(tmp_path):
    root = tmp_path / "examples"
    path = root / "luma" / "one.wav"
    write(path, tone())
    manifest = tmp_path / "rows.jsonl"
    row = {
        "id": "example",
        "voice": "luma",
        "split": "calibration",
        "accepted": True,
        "emotion": "natural",
        "wav": str(path),
    }
    rows = [
        row,
        dict(row, accepted=False),
        dict(row, split="test"),
        dict(row, emotion="triste"),
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows))
    r = report(root, manifest, emotion="natural", neural=False)
    assert r["reference"]["count"] == 1
    assert r["reference"]["w1_by_voice"]["luma"]["f0_span_st"]["w1"] == 0
    assert r["models"] == {}
    json.dumps(r, allow_nan=False)
    with pytest.raises(ValueError):
        report(manifest)
    assert distribution([{"f0_span_st": None}], [{"f0_span_st": 1}]) == {}


def test_actor_phrase_integrity():
    actors = np.array(["a", "a", "b", "b", "c", "c"])
    phrases = np.tile([0, 1], 3)
    seen = np.zeros(len(actors))
    for train, test in folds(actors, phrases, True):
        assert not set(actors[train]) & set(actors[test])
        assert not set(phrases[train]) & set(phrases[test])
        seen += test
    assert np.all(seen == 1)
    demo = []
    for a, p in zip(actors, phrases):
        for i, label in enumerate(LABELS):
            demo.append(
                (
                    {"actor": a, "phrase": int(p), "emotion": label},
                    {"level": i, "power": i * i},
                )
            )
    result, weights = experiment(demo)
    assert result["phrase_only"]["macro_recall"] == 0.25
    assert result["actor_and_phrase_out"]["n"] == len(demo)
    assert weights["w"].shape == (2, len(LABELS))


def test_audit_blocks_test_actors_before_io(tmp_path):
    meta = tmp_path / "manifest.jsonl"
    meta.write_text(
        json.dumps(
            {
                "split": "calibration",
                "actor": "m04",
                "accepted": True,
                "wav": "missing.wav",
            }
        )
    )
    with pytest.raises(ValueError, match="Prepare human"):
        calibration(meta)


def test_acoustic_features_scale():
    x = tone()
    x = x + 0.02 * np.random.default_rng(67).standard_normal(len(x)).astype(np.float32)
    a = features(x, 24000)
    b = features(x * 0.5, 24000)
    assert a and b and set(a) == set(b)
    assert np.allclose(list(a.values()), list(b.values()), atol=0.02)


@pytest.mark.skipif(
    not all((CACHE / m.url.rsplit("/", 1)[1]).is_file() for m in (DNS, SPEAKER)),
    reason="Use the quality command first",
)
def test_onnx_smoke(tmp_path):
    write(tmp_path / "bento" / "a.wav", tone())
    write(tmp_path / "bento" / "b.wav", tone())
    result = report(tmp_path)
    assert result["clips"][0]["speaker_cosine"] == pytest.approx(1.0, abs=1e-5)
    assert result["voices"]["bento"]["dns_repeat_count"] == 2
    assert 0 < result["clips"][0]["dns_sig"] < 5
