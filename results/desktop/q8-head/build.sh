#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root="$(cd ../../.. && pwd)"
lib="$root/build/linux/llama/ggml/src"
ggml="$root/.deps/llama.cpp/ggml"
out="$1"
gcc -c head.S -o "$out/head.o"
g++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wno-unused-function -march=x86-64-v3 \
    -I"$root/src/desktop" -I"$ggml/include" -I"$ggml/src" -I"$ggml/src/ggml-cpu" \
    bench.cpp "$out/head.o" -Wl,--wrap=llmcpu_dense_packed \
    -Wl,--start-group "$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a" -Wl,--end-group \
    -pthread -ldl -lm -o "$out/bench"
