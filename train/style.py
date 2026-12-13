"""Evolutionary optimization of separate synthesis and prosody embeddings."""

import json
import time
from pathlib import Path

import numpy as np
import parselmouth

from bench.score import score_audio
from sopro.acoustic import RATE, VOICES, Acoustic, trim
from train.assets import RUN, prepare

SOURCES = {
    "luma": ["pf_dora", "af_heart", "af_bella", "ff_siwis"],
    "bento": ["pm_alex", "pm_santa", "am_michael", "am_fenrir"],
}


def table(source, policy):
    # Both halves are convex combinations of the same bank, with independent weights.
    return np.concatenate(
        [
            np.einsum("n,ndf->df", weights, source[:, :, i : i + 128])
            for i, weights in zip((0, 128), policy)
        ],
        axis=1,
    ).astype(np.float32)


def quality(x, text, voice):
    m = score_audio(x, text)
    pitch = (
        parselmouth.Sound(x, sampling_frequency=RATE)
        .to_pitch(time_step=0.01, pitch_floor=70, pitch_ceiling=420)
        .selected_array["frequency"]
    )
    p = pitch[pitch > 0]
    med = float(np.median(p)) if len(p) else 1
    span = (
        float(12 * np.log2(np.percentile(p, 90) / np.percentile(p, 10)))
        if len(p) > 5
        else 0.0
    )
    # Loose regularization only. These penalties do not estimate subjective MOS.
    hz = 195 if voice == "luma" else 125
    stats = max(0, abs(np.log2(med / hz)) - 0.28) + max(0, abs(span - 7) - 3) / 4
    loss = (
        0.62 * m["cer"]
        + 0.38 * m["wer"]
        + 0.04 * stats
        + max(0, m["silence_fraction"] - 0.35) * 0.2
        + min(1, m["clip_fraction"] * 200)
    )
    return dict(loss=float(loss), f0=med, span=span, **m)


def initial(rng, n):
    zero = np.array([[1.0, 0, 0, 0]] * 2)
    batch = [zero]
    for i in range(1, 4):
        mixed = zero.copy()
        mixed[:, 0] = [0.5, 0.8]
        mixed[:, i] = [0.5, 0.2]
        batch.append(mixed)
    while len(batch) < n:
        batch.append(
            np.stack([rng.dirichlet([4, 2, 1, 1]), rng.dirichlet([7, 1, 1, 1])])
        )
    return batch


def main():
    prepare()
    start = time.monotonic()
    acoustic = Acoustic(RUN / "kokoro-v1.0.onnx")
    rows = [
        json.loads(l) for l in Path("train/utterances.jsonl").read_text().splitlines()
    ]
    data = [(r["id"], r["text"], acoustic.encode(r["text"], raw=True)) for r in rows]
    banks = np.load(RUN / "voices-v1.0.bin")
    log = RUN / "search.jsonl"
    seen = {}
    if log.is_file():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            seen[(r["voice"], r["id"], r["key"])] = r["loss"]
    rng = np.random.default_rng(608)
    pools = {v: initial(rng, 20) for v in VOICES}
    summary = []
    for stage, (offset, width, keep, children) in enumerate(
        [(0, 12, 5, 10), (12, 36, 4, 5), (48, 72, 3, 0)]
    ):
        for voice in VOICES:
            src = np.stack([banks[k].squeeze(1) for k in SOURCES[voice]])
            results = []
            for i, policy in enumerate(pools[voice]):
                key = policy.astype("<f4").tobytes().hex()
                bank = table(src, policy)
                losses = []
                for idx, text, tok in data[offset : offset + width]:
                    ident = (voice, idx, key)
                    if ident not in seen:
                        y = trim(acoustic.decode(tok, bank[tok.size - 3], 1.0))
                        score = quality(y, text, voice)
                        with log.open("a") as f:
                            print(
                                json.dumps(
                                    dict(
                                        stage=stage,
                                        voice=voice,
                                        id=idx,
                                        key=key,
                                        **score,
                                    ),
                                    ensure_ascii=False,
                                ),
                                file=f,
                            )
                        seen[ident] = score["loss"]
                    losses.append(seen[ident])
                results.append(
                    {
                        "stage": stage,
                        "voice": voice,
                        "loss": float(np.mean(losses)),
                        "n": width,
                        "weights": policy.tolist(),
                    }
                )
                print(
                    f"{time.monotonic() - start:.1f}s {stage=} {voice} {i + 1}/{len(pools[voice])} loss={np.mean(losses):.4f}",
                    flush=True,
                )
            results.sort(key=lambda r: r["loss"])
            summary.extend(results)
            (RUN / "ranking.json").write_text(json.dumps(summary, indent=2))
            elite = [np.array(r["weights"]) for r in results[:keep]]
            pools[voice] = elite.copy()
            for j in range(children):
                parent = elite[j % keep]
                child = np.stack(
                    [rng.dirichlet(row * (18 + stage * 20) + 0.6) for row in parent]
                )
                pools[voice].append(child)


if __name__ == "__main__":
    main()
