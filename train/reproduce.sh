#!/bin/sh
# Run from the checkout root on Apple Silicon. Results are kept outside the checkout's index.
set -eu
uv sync --locked --extra lab
export PATH="$PWD/.venv/bin:$PATH"
python -m train.assets --fleurs
python -m train.style
python -m train.pairs
python -m train.contour
python -m train.select
mkdir -p results
for report in prosody selected calibration ranking; do
    cp "runs/$report.json" results/
done
python -m pytest -q
sh bench/evaluate.sh
for mode in base final; do
    python -m quality "runs/$mode" --out "results/$mode-quality.json"
done
