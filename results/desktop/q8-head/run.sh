#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out="$1"
rounds="${2:-8}"
reps="${3:-6}"
columns="${4:-1}"
mkdir "$out"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/llmcpu50.XXXXXXXX")"
trap 'rm -f -- "$tmp/head.o" "$tmp/bench" && rmdir -- "$tmp"' EXIT
sha256sum head.S head.hpp check.hpp bench.cpp run.sh build.sh audit.py > "$out/inputs.sha256"
taskset -c 2 bash build.sh "$tmp"
sha256sum "$tmp/bench" | cut -d' ' -f1 > "$out/executable.sha256"
taskset -c 2 env -i PATH="$PATH" LLMCPU_AVX512=512 "$tmp/bench" | tee "$out/guard.log"
grep -q '^PASS guarded ' "$out/guard.log"
taskset -c 0,2,4 env -i PATH="$PATH" LLMCPU_AVX512=512 LLMCPU_TRACE=1 \
    "$tmp/bench" "$rounds" "$reps" "$columns" > "$out/raw.jsonl" 2> "$out/trace.log"
sha256sum -c "$out/inputs.sha256"
test "$(sha256sum "$tmp/bench" | cut -d' ' -f1)" = "$(cat "$out/executable.sha256")"
taskset -c 2 python3 -BS audit.py "$out" "$rounds" "$reps" "$columns" | tee "$out/summary.txt"
