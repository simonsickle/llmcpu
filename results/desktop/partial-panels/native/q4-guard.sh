#!/bin/bash
set -euo pipefail
src="$1"
lib="$2"
out="$3"
here="$(cd "$(dirname "$0")" && pwd)"
ggml="$src/.deps/llama.cpp/ggml"
if [[ ! -d "$ggml" ]]; then ggml="$PWD/.deps/llama.cpp/ggml"; fi
if [[ ! -f "$lib/libggml.a" ]]; then lib="$lib/llama/ggml/src"; fi
test ! -e "$out"
g++ -std=c++17 -O3 -DNDEBUG -march=x86-64-v3 -Wall -Wextra -Wno-unused-function \
    -I"$src/src/desktop" -I"$ggml/include" -I"$ggml/src" -I"$ggml/src/ggml-cpu" \
    "$here/q4-guard.cpp" -Wl,--start-group "$lib/libggml-cpu.a" "$lib/libggml.a" \
    "$lib/libggml-base.a" -Wl,--end-group -ldl -lm -pthread -o "$out"
for mode in 0 1 2 3; do
    env -i PATH="$PATH" LLMCPU_Q40_TAIL="$mode" "$out" "$((mode & 3))"
done
for option in LLMCPU_VNNI=0 LLMCPU_AVX512=256 LLMCPU_AVX512=0 LLMCPU_NO_OFFSETS=1 LLMCPU_NO_GROUPS=1 \
              LLMCPU_NO_PAIRS=1 LLMCPU_NO_SGEMM=1 LLMCPU_RAW_Q40=0 LLMCPU_STOCK=1; do
    env -i PATH="$PATH" LLMCPU_Q40_TAIL=3 "$option" "$out" 0
done
for bad in 4 00 01 1x; do
    env -i PATH="$PATH" LLMCPU_Q40_TAIL="$bad" "$out" 0
done
env -i PATH="$PATH" LLMCPU_Q40_TAIL=3 LLMCPU_Q40_LARGE=0 "$out" 1
env -i PATH="$PATH" LLMCPU_Q40_TAIL=2 LLMCPU_Q40_LARGE=0 "$out" 0
