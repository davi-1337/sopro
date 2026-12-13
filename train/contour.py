"""Fit a shared two-head neural prosody model to FLEURS PT-BR training audio."""

import itertools
import json
import tarfile
import time
from io import BytesIO
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import parselmouth
import soundfile as sf
from safetensors.numpy import save_file

from sopro.prosody import predict, windows
from train.assets import RUN, fleurs


def acoustic_targets(a, sr, text):
    p = (
        parselmouth.Sound(a, sampling_frequency=sr)
        .to_pitch(time_step=0.01, pitch_floor=70, pitch_ceiling=420)
        .selected_array["frequency"]
    )
    indices = np.flatnonzero(p > 0)
    if len(indices) < 70:
        return None
    duration = (indices[-1] - indices[0] + 1) / 100
    if not 0.032 < duration / len(text) < 0.128:
        return None
    pos = indices - indices[0]
    f0 = 12 * np.log2(p[indices] / np.median(p[indices]))
    knots = np.linspace(0, pos[-1], 9)
    contour = []
    for start, end in itertools.pairwise(knots):
        bin_f0 = f0[(pos >= start) & (pos <= end)]
        contour.append(np.median(bin_f0) if len(bin_f0) else 0.0)
    c = np.clip(contour, -8, 8)
    return [float(np.log(duration / len(text))), *(c - c.mean()).tolist()]


def features():
    keys = []
    meta, archive = fleurs()
    labels = {
        r[1]: r for r in (line.split("\t") for line in meta.read_text().splitlines())
    }
    x, y, groups, lengths = [], [], [], []
    with tarfile.open(archive, "r|gz") as stream:
        for item in stream:
            name = Path(item.name).name
            if name not in labels or not item.isfile():
                continue
            idx, _, text, _, _, _, sex = labels[name]
            a, sr = sf.read(BytesIO(stream.extractfile(item).read()))
            if not 25 <= len(text) <= 250 or a.ndim != 1:
                continue
            target = acoustic_targets(a, sr, text)
            if target is None:
                continue
            keys.append(idx + "-" + sex)
            x.append(windows(text, "luma" if sex == "FEMALE" else "bento"))
            y.append(target)
            groups.append(int(idx))
            lengths.append(len(a) / sr)
            if len(y) % 300 == 0:
                print("extracted", len(y), flush=True)
    np.savez(
        RUN / "corpus.npz",
        x=np.stack(x),
        y=np.array(y, dtype=np.float32),
        group=groups,
        keys=keys,
        seconds=lengths,
    )


def forward(w, x):
    a = mx.tanh(x @ w["w0"] + w["b0"])
    pad = mx.pad(a, ((0, 0), (1, 1), (0, 0)))
    h = a + mx.tanh(
        mx.concatenate([pad[:, i : i + 8] for i in range(3)], axis=2) @ w["w1"]
        + w["b1"]
    )
    p = (h @ w["wp"] + w["bp"]).squeeze(-1)
    d = h.mean(1) @ w["wd"] + w["bd"]
    return mx.concatenate([d, p - p.mean(1, keepdims=True)], axis=1)


def objective(w, x, y):
    e = forward(w, x) - y
    huber = mx.sqrt(1 + e * e) - 1
    return huber[:, 0].mean() * 0.35 + huber[:, 1:].mean()


def fit():
    z = np.load(RUN / "corpus.npz")
    synthetic = {
        r["key"]: r["stats"]
        for r in map(json.loads, (RUN / "paired.jsonl").read_text().splitlines())
    }
    ok = np.array([synthetic.get(k) is not None for k in z["keys"]])
    if ok.sum() < len(ok) * 0.9:
        raise RuntimeError(
            "Complete train.pairs before training the residual controller."
        )
    g = z["group"][ok]
    x = z["x"][ok]
    natural = z["y"][ok]
    base = np.asarray([synthetic[k] for k in z["keys"][ok]], np.float32)
    y = natural - base
    # Prompt identities, including repeated readings, stay entirely in a single split.
    masks = [g % 10 >= 2, g % 10 == 1, g % 10 == 0]
    train, val, test = masks
    mu = x[train].mean((0, 1))
    scale = x[train].std((0, 1)).clip(0.01)
    center = np.zeros(1, np.float32)
    # A global correction must reach the exported graph. Keep zero as the origin.
    target = y.copy()
    target[:, 0] = (y[:, 0] - center) / 0.2
    target[:, 1:] /= 3
    X = mx.array(((x - mu) / scale).clip(-3, 3))
    Y = mx.array(target)
    rng = np.random.default_rng(221)
    w = {}
    for name, ni, no in [
        ("0", x.shape[-1], 32),
        ("1", 96, 32),
        ("p", 32, 1),
        ("d", 32, 1),
    ]:
        w["w" + name] = mx.array(
            rng.normal(size=(ni, no)).astype(np.float32) / np.float32(ni**0.5)
        )
        w["b" + name] = mx.zeros((no,))
    update = mx.value_and_grad(objective)
    opt = optim.AdamW(learning_rate=0.002, weight_decay=0.01)
    best = np.inf
    idx = np.where(train)[0]

    def evaluate(mask):
        subset = mx.array(np.where(mask)[0])
        return objective(w, X[subset], Y[subset]).item()

    for epoch in range(100):
        rng.shuffle(idx)
        for start in range(0, len(idx), 64):
            batch = mx.array(idx[start : start + 64])
            _loss, grads = update(w, X[batch], Y[batch])
            w = opt.apply_gradients(grads, w)
            mx.eval(w, opt.state)
        metric = evaluate(val)
        if metric < best:
            best = metric
            best_epoch = epoch
            best_w = {k: np.array(v) for k, v in w.items()}
        if epoch - best_epoch >= 12:
            break
    weights = {**best_w, "mean": mu, "scale": scale, "center": center}
    save_file(weights, str(RUN / "contour.safetensors"))
    pitch, duration = zip(*(predict(row, weights) for row in x[test]))
    actual = y[test]
    pred = np.asarray(pitch)
    duration = np.asarray(duration)
    desc = {
        "paired": int(ok.sum()),
        "extracted": len(ok),
        "base_mae_duration": float(np.mean(abs(actual[:, 0]))),
        "corrected_mae_duration": float(
            np.mean(abs(actual[:, 0] - np.clip(duration, -0.07, 0.07)))
        ),
        "base_mae_pitch": float(np.mean(abs(actual[:, 1:]))),
        "corrected_mae_pitch": float(
            np.mean(abs(actual[:, 1:] - np.clip(pred, -1.5, 1.5)))
        ),
        "samples": [int(m.sum()) for m in masks],
        "hours": [float(z["seconds"][ok][m].sum() / 3600) for m in masks],
        "unique_texts": [len(set(g[m])) for m in masks],
        "weights": sum(v.size for v in best_w.values()),
        "epoch": best_epoch + 1,
        "epochs_run": epoch + 1,
        "mae_log_duration": float(np.mean(abs(actual[:, 0] - duration))),
        "mae_pitch": float(np.mean(abs(actual[:, 1:] - pitch))),
        "mae_pitch_mean": float(np.mean(abs(actual[:, 1:] - y[train, 1:].mean(0)))),
    }
    (RUN / "prosody.json").write_text(json.dumps(desc, indent=2))
    print(desc)


if __name__ == "__main__":
    start = time.monotonic()
    if not (RUN / "corpus.npz").is_file():
        features()
    fit()
    print("seconds", time.monotonic() - start)
