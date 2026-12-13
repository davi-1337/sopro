import json
from pathlib import Path

import numpy as np

from sopro.emotion import EMOTIONS
from sopro.semantic import CHECKPOINT, embed, route

rows = [json.loads(l) for l in Path("train/affect.jsonl").read_text().splitlines()]
train = [r for r in rows if r["split"] == "train"]
X = np.stack([embed(row["text"]) for row in train])
mu = X.mean(0)
Y = np.eye(len(EMOTIONS))[[EMOTIONS.index(r["emotion"]) for r in train]]
w = (X - mu).T @ np.linalg.solve(
    (X - mu) @ (X - mu).T + 0.45 * np.eye(len(train)), Y - Y.mean(0)
)
np.savez(CHECKPOINT, w=w.astype(np.float32), mu=mu.astype(np.float32))
matrix = {k: [0] * len(EMOTIONS) for k in EMOTIONS}
for r in rows:
    if r["split"] == "dev":
        matrix[r["emotion"]][EMOTIONS.index(route(r["text"]))] += 1
report = {
    "classes": EMOTIONS,
    "confusion": matrix,
    "correct": sum(matrix[k][i] for i, k in enumerate(EMOTIONS)),
    "n": sum(sum(v) for v in matrix.values()),
}
print(report)
Path("results/semantic.json").write_text(json.dumps(report, indent=2))
