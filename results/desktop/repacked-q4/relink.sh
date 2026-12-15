#!/bin/bash
# Link the unchanged guarded synthetic checker to the staged GGML archive.
# Argument 1 is the directory containing libggml-cpu.a, ...-base.a and ...a.
set -euo pipefail
lib=$(realpath "$1")
root="$PWD"
cd "$(dirname "$0")"
ggml="$root/.deps/llama.cpp/ggml"
g++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wno-unused-function -march=x86-64-v3 \
    -I"$root/src/desktop" -I"$ggml/include" -I"$ggml/src" -I"$ggml/src/ggml-cpu" \
    bench.cpp bridge.cpp -Wl,--wrap=ggml_gemv_q4_K_8x8_q8_K \
    -Wl,--start-group "$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a" -Wl,--end-group \
    -ldl -lm -pthread -o check
taskset -c 2 env -i PATH="$PATH" LLMCPU_AVX512=512 LLMCPU_TRACE=1 LLMCPU_Q4_REPACK_GEMV=1 ./check \
    2> dispatch.log |tee guard.log
grep -q '^PASS guarded comparisons=4563 FP32=424008' guard.log
grep -q '^llmcpu Q4_K packed x16 AVX-512 VNNI$' dispatch.log
echo "Enabled packed x16 dispatcher and transformed x8 kernel match stock"
