import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io.wavfile import write

from bench.compare import compare
from bench.score import RATE, VOICES, errors, evaluate, load_prompts, score_audio


class TestBench(unittest.TestCase):
    def test_paired_bootstrap(self):
        def report(a, b):
            return {
                "asr": {},
                "split": "test",
                "sample_rate": RATE,
                "results": [
                    {
                        "voice": voice,
                        **r,
                        "words": 2,
                        "chars": 4,
                        "word_edits": e,
                        "char_edits": e,
                    }
                    for r in load_prompts("test")
                    for voice, e in zip(VOICES, (a, b), strict=True)
                ],
            }

        delta = compare(report(2, 1), report(0, 2), draws=100)["after_minus_before"]
        self.assertEqual(delta["wer"]["percentile_95"], [-0.25, -0.25])
        self.assertEqual(delta["cer"]["delta"], -0.125)
        missing = report(0, 0)
        missing["results"].pop()
        with self.assertRaises(ValueError):
            compare(report(0, 0), missing)

    def test_prompts(self):
        dev, test = load_prompts("dev"), load_prompts("test")
        self.assertEqual(len(dev), 12)
        self.assertEqual(len(test), 20)
        for key in ("id", "text"):
            self.assertEqual(len({r[key] for r in dev + test}), 32)
        for r in dev + test:
            self.assertRegex(r["id"], r"^" + r["split"] + r"\d{2}$")
            self.assertNotRegex(r["text"], r"\d")

    def test_transcription(self):
        self.assertEqual(errors("Água... limpa", "a\u0301gua LIMPA!")["wer"], 0)
        self.assertEqual(errors("não", "nao")["cer"], 1 / 3)
        self.assertEqual(errors("sim", "")["wer"], 1)
        self.assertEqual(errors("sim", "sim sim sim")["wer"], 2)
        with self.assertRaises(ValueError):
            errors("!", "")

    @patch("bench.score.transcribe", return_value="oi")
    def test_signal(self, asr):
        for bad in ([], [[0]], [np.inf], [np.nan]):
            with self.assertRaises(ValueError):
                score_audio(bad, "oi")
        with self.assertRaises(ValueError):
            score_audio([0.0], "oi", 16000)
        asr.assert_not_called()
        x = np.r_[np.zeros(RATE // 2), np.ones(RATE // 2)]
        scores = score_audio(x, "Oi!")
        self.assertEqual(scores["peak"], 1.0)
        self.assertEqual(scores["clip_fraction"], 0.5)
        self.assertEqual(scores["silence_fraction"], 0.5)
        self.assertAlmostEqual(scores["rms_dbfs"], -3.0103, places=4)

    @patch("bench.score.version", return_value="mock")
    @patch("bench.score.transcribe", side_effect=["a b", "", "a b", "c"])
    @patch(
        "bench.score.load_prompts",
        return_value=[{"id": "x", "text": "a b"}, {"id": "y", "text": "c"}],
    )
    def test_report(self, *_):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                evaluate(p, "test")
            for voice in VOICES:
                (p / voice).mkdir()
                for item in ("x", "y"):
                    write(
                        p / voice / f"{item}.wav", RATE, np.zeros(RATE, dtype=np.int16)
                    )
            report = evaluate(p, "test")
        self.assertEqual(report["summary"]["wer"], 1 / 6)
        self.assertEqual(report["summary"]["mean_silence_fraction"], 1)
        self.assertEqual(report["voices"]["luma"]["wer"], 1 / 3)
        self.assertEqual(report["voices"]["bento"]["cer"], 0)
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
