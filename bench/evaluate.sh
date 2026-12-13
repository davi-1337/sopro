#!/bin/sh
set -eu
export PATH="$PWD/.venv/bin:$PATH"
mkdir -p results
python -m bench.render runs/base --split test --base
python -m bench.render runs/final --split test --model artifacts/sopro.onnx
for variant in base final; do
    cp "runs/$variant/timing.json" "results/$variant-time.json"
    python -m bench.score "runs/$variant" --split test --out "results/$variant.json"
done
python -m bench.compare results/base.json results/final.json --out results/changes.json
python -m bench.paired
python -m bench.acoustic_interval
for variant in base final; do
    python -m bench.second "runs/$variant" --out "results/$variant-turbo.json"
done
python -m bench.compare results/base-turbo.json results/final-turbo.json --out results/changes-turbo.json
