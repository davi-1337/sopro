"""Parity between the NumPy controller + two stages, and the fused export."""

from pathlib import Path

import numpy as np
import onnx
import pytest

from sopro.acoustic import Acoustic
from sopro.engine import Sopro
from sopro.prosody import controls
from train.export import patch


@pytest.mark.skipif(
    not Path("runs/kokoro-v1.0.onnx").exists(), reason="Fetch the source graph first"
)
def test_fusion(tmp_path):
    shapes = {
        "w0": (15, 32),
        "w1": (96, 32),
        "wp": (32, 1),
        "wd": (32, 1),
        "b0": (32,),
        "b1": (32,),
        "bp": (1,),
        "bd": (1,),
        "mean": (15,),
    }
    gen = np.random.default_rng(44)
    w = {
        key: gen.normal(scale=0.08, size=shape).astype(np.float32)
        for key, shape in shapes.items()
    }
    w.update(scale=np.ones(15, np.float32), center=np.zeros(1, np.float32))
    src = np.load("runs/voices-v1.0.bin")
    banks = np.stack([src[v].squeeze(1) for v in ("pf_dora", "pm_alex")])
    onnx.save(
        patch(w, banks, np.array([0.0, 0.8]), fused=True), tmp_path / "fused.onnx"
    )
    onnx.save(patch(None, None, None, fused=False), tmp_path / "aux.onnx")
    s = Sopro(tmp_path / "fused.onnx")
    aux = Acoustic(tmp_path / "aux.onnx")
    base = Acoustic("runs/kokoro-v1.0.onnx")
    t = "Que dia bonito!"
    tok = base.encode(t)
    original = base.decode(tok, banks[0][tok.size - 3], 1.0)
    np.testing.assert_allclose(original, s.segment(t, "luma", 1.0), atol=1e-5)
    gain, speed = controls(t, "bento", w, 0.8)
    expected = aux.decode(tok, banks[1][tok.size - 3], speed, gain)
    actual = s.segment(t, "bento", 1.0)
    assert expected.shape == actual.shape
    assert np.sqrt(np.mean((expected - actual) ** 2)) < 0.002
