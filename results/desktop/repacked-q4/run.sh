#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out="$1"
rounds="${2:-12}"
reps="${3:-24}"
mkdir "$out"
sha256sum -c checked.sha256
cp checked.sha256 "$out/inputs.sha256"
taskset -c 2 env -i PATH="$PATH" LLMCPU_AVX512=512 ./bench |tee "$out/guard.log"
grep -q '^PASS guarded ' "$out/guard.log"
taskset -c 0,2,4 env -i PATH="$PATH" LLMCPU_AVX512=512 LLMCPU_TRACE=1 ./bench "$rounds" "$reps" \
     > "$out/raw.jsonl" 2> "$out/trace.log"
grep -q 'llmcpu Q4_K GEMV AVX-512 VNNI' "$out/trace.log"
sha256sum -c checked.sha256
python3 -BS audit.py "$out" "$rounds" "$reps" |tee "$out/summary.txt"
