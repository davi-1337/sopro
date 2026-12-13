#!/bin/sh
# Works independently from the base ONNX graph.
set -eu
uv sync --locked --extra lab --extra expressivo
export PATH="$PWD/.venv/bin:$PATH"
mkdir -p runs results
python -m human.prepare
python -m train.affect
python -m train.semantic
python -m train.perform
python -m train.emotional
python -m lab.search
python -m train.policy
python -m lab.audition --system qwen
python -m lab.anchors
python -m bench.modes preview
for mode in expressivo conversa; do
    python -m bench.modes "$mode"
    cp "runs/$mode/timing.json" "results/$mode-time.json"
    python -m quality "runs/$mode" --out "results/$mode-quality.json"
    python -m bench.score "runs/$mode" --split test --out "results/$mode.json"
    python -m bench.second "runs/$mode" --out "results/$mode-turbo.json"
done
