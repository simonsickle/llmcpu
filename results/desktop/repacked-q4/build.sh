#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root="$(cd ../../.. && pwd)"
lib="$root/build/linux/llama/ggml/src"
ggml="$root/.deps/llama.cpp/ggml"
gcc -c q4gemv.S -o q4gemv.o
g++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wno-unused-function -march=x86-64-v3 \
    -I"$root/src/desktop" -I"$ggml/include" -I"$ggml/src" -I"$ggml/src/ggml-cpu" \
    bench.cpp q4gemv.o -Wl,--wrap=ggml_gemv_q4_K_8x8_q8_K \
    -Wl,--start-group "$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a" -Wl,--end-group \
    -ldl -lm -pthread -o bench
sha256sum q4gemv.S bench.cpp bench > checked.sha256
