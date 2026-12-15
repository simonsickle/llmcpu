#!/usr/bin/env bash
# Run from the repository root. Use an already built patched Linux checkout.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
src=$(cd "$1" && pwd)
lib=$(cd "$2/llama/ggml/src" && pwd)
exe=$3
ggml="$PWD/.deps/llama.cpp/ggml"
test ! -e "$exe"
if test -r "$d/candidate.sha256"; then
    (cd "$src" && sha256sum -c "$d/candidate.sha256")
else
    (cd "$src" && sha256sum -c "$d/../candidate.sha256")
fi
g++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wno-unused-function -march=x86-64-v3 \
    -I"$src/src/desktop" -I"$ggml/include" -I"$ggml/src" -I"$ggml/src/ggml-cpu" \
    "$d/graph.cpp" -Wl,--wrap=llmcpu_mxvbmi_1 -Wl,--wrap=llmcpu_mxvbmi_2 -Wl,--wrap=llmcpu_mxprepare512 \
    -Wl,--start-group "$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a" -Wl,--end-group \
    -pthread -ldl -lm -o "$exe"
sha256sum "$exe"
