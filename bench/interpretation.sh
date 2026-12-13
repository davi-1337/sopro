#!/bin/sh
set -eu
export PATH="$PWD/.venv/bin:$PATH"
python -m train.emotional --independent
for subset in "" "--holdout"; do
    python -m bench.contrast sopro --model artifacts/sopro.onnx --independent $subset
    python -m bench.contrast sopro --model artifacts/sopro.onnx $subset
done
for mode in expressivo conversa; do
    python -m bench.contrast "$mode"
done
