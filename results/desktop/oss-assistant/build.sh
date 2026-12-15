#!/usr/bin/env bash
set -euo pipefail
# Run in a Linux checkout built per scripts/build... with the static CPU backend.
dir=$(dirname "$0")
out=$1
src=$PWD/.deps/llama.cpp
lib=$PWD/build/linux/llama
ggml=$lib/ggml/src
test -d "$(dirname "$out")" && test ! -e "$out" || exit 2
"${CXX:-c++}" -O3 -DNDEBUG -std=c++17 -Wall -Wextra -pthread -DGGML_USE_CPU \
    -I"$src/include" -I"$src/ggml/include" "$dir/draft.cpp" \
    -Wl,--start-group "$lib/src/libllama.a" "$ggml/libggml.a" \
    "$ggml/libggml-cpu.a" "$ggml/libggml-base.a" -Wl,--end-group \
    -ldl -lm -lcrypto -o "$out"
