import numpy as np
import onnxruntime as ort
from kokoro_onnx.tokenizer import Tokenizer

RATE = 24000
VOICES = ("luma", "bento")


class Acoustic:
    def __init__(self, path):
        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = 5
        cfg.inter_op_num_threads = 1
        cfg.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(path), sess_options=cfg, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer()
        self.adaptive = "pitch_gain" in {i.name for i in self.session.get_inputs()}

    def phonemes(self, text):
        ph = self.tokenizer.phonemize(text, "pt-br")
        # espeak-ng sometimes spells a standalone accented vowel before punctuation.
        return ph.replace("ˌɔsirkũŋflˈɛksʊ", "ˈo").replace("ˌɛaɡˈudʊ", "ˈɛ")

    def encode(self, text, *, raw=False):
        ph = self.tokenizer.phonemize(text, "pt-br") if raw else self.phonemes(text)
        ids = self.tokenizer.tokenize(ph)
        if not ids or len(ids) > 510:
            raise ValueError("Trecho sem pronúncia ou longo demais.")
        return np.array([[0, *ids, 0]], np.int64)

    def decode(self, tokens, style, speed, gain=None):
        feeds = {
            "tokens": tokens,
            "style": np.asarray(style, np.float32).reshape(1, 256),
            "speed": np.asarray([speed], np.float32),
        }
        if self.adaptive:
            feeds["pitch_gain"] = np.asarray(
                gain if gain is not None else np.ones(8), np.float32
            ).reshape(1, 1, 8)
        x = self.session.run(["audio"], feeds)[0].reshape(-1)
        if not x.size or not np.isfinite(x).all():
            raise ValueError("A síntese falhou. Tente um trecho mais curto.")
        return x


def trim(x):
    # Retain weak onsets and releases. Fade only the very edges.
    active = np.flatnonzero(np.abs(x) > 0.002)
    if not active.size:
        raise ValueError("Áudio vazio.")
    x = x[max(0, active[0] - 1200) : active[-1] + 1920].copy()
    n = min(len(x) // 2, 120)
    if n:
        fade = np.linspace(0, 1, n)
        x[:n] *= fade
        x[-n:] *= fade[::-1]
    return x
