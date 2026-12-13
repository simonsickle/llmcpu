#!/usr/bin/env bash
# Independent optimized llama-bench speed check. No prompt, one sequence.
set -eu
dir=${LLAMA:-.deps/llama.cpp-v1.1.1}
mkdir -p results/bf16
for model in "$@"; do
    "$dir/build/bin/llama-bench" -m "models/$model/bf16.gguf" -ngl 0 -t 1,2,3,4,5 \
        -p 0 -n 24 -r 3 -o json >"results/bf16/$model-llama-sweep.json"
done
