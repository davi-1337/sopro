"""Choose a delivery style with regularized least squares over paired render costs."""

import json
from pathlib import Path

import numpy as np

from quality.acoustics import pitch, read_wav
from sopro.policy import FILE, SPEAKERS, context


def reference():
    stats = {}
    for line in Path("human/private/manifest.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["split"] != "calibration" or not r["signal_ok"]:
            continue
        x, sr = read_wav(Path(r["wav"]))
        p = pitch(x, sr)
        if p["f0_local_motion_st"]:
            stats.setdefault((r["voice"], r["emotion"]), []).append(
                [p["f0_span_st"], p["f0_local_motion_st"]]
            )
    return {k: np.median(v, axis=0) for k, v in stats.items()}


def cost(r, ref):
    mood = {"surpresa": "alegre", "empolgada": "alegre", "calma": "natural"}.get(
        r["emotion"], r["emotion"]
    )
    target = ref[r["voice"], mood]
    measured = np.array([r["f0_span_st"] or 0.0, r["f0_local_motion_st"] or 0.0])
    pitch_gap = np.minimum(1, np.abs(np.log((measured + 0.1) / (target + 0.1)))).mean()
    pause = min(1.0, max(0.0, r["max_pause_ms"] - 370) / 750)
    length = min(
        1.0,
        max(0.0, abs(np.log((r["seconds"] + 0.01) / len(r["text"]) / 0.066)) - 0.28)
        * 2.0,
    )
    return (
        0.33 * min(1.0, r["cer"])
        + 0.28 * min(1.0, r["wer"])
        + 0.14 * pitch_gap
        + 0.15 * pause
        + 0.10 * length
    )


def export_reference(ref):
    Path("sopro/ranges.json").write_text(
        json.dumps(
            {
                voice: {
                    mood: ref[voice, mood].tolist()
                    for mood in ("natural", "alegre", "triste")
                }
                for voice in SPEAKERS
            },
            indent=2,
        )
        + "\n"
    )


def main():
    ref = reference()
    export_reference(ref)
    out = {}
    report = {}
    for v in SPEAKERS:
        x = []
        y = []
        for i in range(192):
            rs = [
                json.loads(Path(f"runs/direction/{v}-{i:03}-{k}.json").read_text())
                for k in range(3)
            ]
            r = rs[0]
            assert len({a["text"] for a in rs}) == 1 and r["split"] == "train"
            x.append(context(r["text"], r["emotion"]))
            y.append([cost(row, ref) for row in rs])
        X = np.array(x)
        Y = np.array(y)

        def fit(a, b):
            return np.linalg.solve(
                a.T @ a + 12 * np.eye(a.shape[1]), a.T @ (b - b.mean(1, keepdims=True))
            )

        out[v] = fit(X, Y).astype(np.float32)
        # Same sentence, speaker and all three counterfactuals stay in one fold.
        pred = np.zeros(len(Y), int)
        for fold in range(6):
            mask = np.arange(len(Y)) % 6 == fold
            pred[mask] = (X[mask] @ fit(X[~mask], Y[~mask])).argmin(1)
        report[v] = {
            "count": len(Y),
            "means": Y.mean(0).tolist(),
            "crossfit": float(Y[np.arange(len(Y)), pred].mean()),
            "counts": np.bincount(pred, minlength=3).tolist(),
        }
        # Keep the best constant choice if the contextual model fails to improve it.
        if report[v]["crossfit"] > min(report[v]["means"]):
            report[v]["constant"] = int(Y.mean(0).argmin())
            out[v][:] = 0.0
            out[v][0, report[v]["constant"]] = -1.0
    np.savez(FILE, **out)
    Path("results/direction.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
