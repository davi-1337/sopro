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
python -m pytest -q
sh bench/evaluate.sh
