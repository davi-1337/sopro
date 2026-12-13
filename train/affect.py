"""Score conservative automatic routing on the separate development set."""

import json

from sopro.emotion import EMOTIONS, ROOT, lexical


def main():
    data = (ROOT / "train/affect.jsonl").read_text().splitlines()
    matrix = {k: [0] * len(EMOTIONS) for k in EMOTIONS}
    for r in map(json.loads, data):
        if r["split"] == "dev":
            matrix[r["emotion"]][EMOTIONS.index(lexical(r["text"]))] += 1
    report = {
        "classes": EMOTIONS,
        "confusion": matrix,
        "correct": sum(matrix[k][i] for i, k in enumerate(EMOTIONS)),
        "n": sum(sum(v) for v in matrix.values()),
    }
    print(report)
    (ROOT / "results/affect.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
