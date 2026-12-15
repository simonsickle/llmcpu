#!/bin/bash
set -eu
prompt="Write a detailed guide to reading a PostgreSQL query plan. Explain how to interpret estimated costs, actual row counts, loops, and buffer reads. Use a realistic example of a slow join and show how to improve it. Begin with the basics for a developer who is new to SQL performance tuning."
mkdir -p results-q4
run() {
    local name=$1 threads=$2 mask=$3 steps=$4 trials=$5
    shift 5
    python3 scripts/local.py qwen4 "$prompt" --ctx 2048 --steps "$steps" --bench "$trials" --threads "$threads" --mask "$mask" "$@" > "results-q4/$name.json"
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(sys.argv[1],d["weights"],d["draft"],d["median_tps"],d["median_wall_tps"],d["median_ttft_s"],flush=True)' "results-q4/$name.json"
}

run t8 8 0x5555 64 1 --weights mapped
run t16 16 0x55555555 64 1 --weights mapped
run t32 32 0xffffffff 64 1 --weights mapped
run t12 12 0x555555 64 1 --weights mapped
run t10 10 0x55555 64 1 --weights mapped
run direct 12 0x555555 128 3 --weights mapped
run hybrid 12 0x555555 128 3 --weights mapped --low-latency
run repack 12 0x555555 128 3 --weights repack --tuned-ops
run t14 14 0x5555555 128 3 --weights mapped
