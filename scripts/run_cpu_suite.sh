#!/usr/bin/env bash
# Run after building both engines and obtaining the shared checkpoints.
# Keep benchmarks sequential. Even two 4-thread teams can distort these rates.
set -euo pipefail
if (($# == 0)); then set -- q05 q15 q30 tiny; fi
mkdir -p results/bf16
python3 scripts/hardware.py > results/bf16/machine.json
build/check-bf bandwidth | tee results/bf16/bandwidth.txt
for model in "$@"; do
    python3 scripts/qwen_quality.py "$model"
    python3 scripts/qwen_quality.py --grouped "$model"
    python3 scripts/qwen_context.py "$model"
    python3 scripts/qwen_bench.py chat "$model"
    if [[ $model != tiny ]]; then
        scripts/reference_sweep.sh "$model"
        python3 scripts/qwen_bench.py sweep "$model"
        python3 scripts/qwen_bench.py streams "$model"
        python3 scripts/qwen_bench.py long "$model"
        python3 scripts/qwen_bench.py lookup "$model"
    fi
done
