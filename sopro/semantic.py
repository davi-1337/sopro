"""Sentence-level emotion prediction using an int8 multilingual sentence encoder."""

from functools import cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

REPO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REV = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
CHECKPOINT = Path(__file__).with_name("affect.npz")


@cache
def encoder():
    from tokenizers import Tokenizer

    model = hf_hub_download(REPO, "onnx/model_qint8_arm64.onnx", revision=REV)
    tokenizer = Tokenizer.from_file(
        hf_hub_download(REPO, "tokenizer.json", revision=REV)
    )
    tokenizer.enable_truncation(max_length=128)
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 3
    cfg.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(
        model, sess_options=cfg, providers=["CPUExecutionProvider"]
    ), tokenizer


def embed(text):
    model, tokenizer = encoder()
    tokens = tokenizer.encode(text)
    inputs = {
        "input_ids": tokens.ids,
        "attention_mask": tokens.attention_mask,
        "token_type_ids": tokens.type_ids,
    }
    embeddings = model.run(
        None,
        {k.name: np.asarray([inputs[k.name]], np.int64) for k in model.get_inputs()},
    )[0]
    mask = np.array(tokens.attention_mask)
    x = mask @ embeddings[0] / max(1, mask.sum())
    return x / max(np.linalg.norm(x), 1e-6)


@cache
def weights():
    with np.load(CHECKPOINT) as f:
        return f["w"], f["mu"]


def route(text):
    from .emotion import EMOTIONS

    w, mu = weights()
    y = (embed(text) - mu) @ w
    i = int(y.argmax())
    if y[i] < 0.12 or y[i] - np.partition(y, -2)[-2] < 0.055:
        return "natural"
    return EMOTIONS[i]
