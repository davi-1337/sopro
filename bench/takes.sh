#!/bin/sh
set -eu
export PATH="$PWD/.venv/bin:$PATH"
python -m bench.takes
python -m bench.second runs/takes-selected --out results/takes-turbo.json
python -m bench.compare results/expressivo-turbo.json results/takes-turbo.json --out results/takes-changes.json
