#!/usr/bin/env bash
# Run in a Linux x86-64 checkout with the pinned static desktop build.
set -euo pipefail
test "$#" -ge 1 && test "$#" -le 2 || { echo "usage: build.sh NEW-EXECUTABLE [BUILD-DIR]" >&2; exit 2; }
exe=$1
lib=${2:-build/linux}/llama
ggml=$lib/ggml/src
src=$(cd "$(dirname "$0")" && pwd)
test ! -e "$exe" && test ! -L "$exe" && test -d "$(dirname "$exe")" || exit 2
archives=("$lib/src/libllama.a" "$ggml/libggml.a" "$ggml/libggml-cpu.a" "$ggml/libggml-base.a")
"${CXX:-c++}" -O3 -DNDEBUG -std=c++17 -Wall -Wextra -pthread -DGGML_USE_CPU \
    -I.deps/llama.cpp/include -I.deps/llama.cpp/ggml/include -Isrc/desktop "$src/replay.cpp" \
    -Wl,--wrap=llmcpu_mx_strip -Wl,--wrap=llmcpu_hint \
    -Wl,--start-group "${archives[@]}" -Wl,--end-group -ldl -lm -lcrypto -o "$exe"
nm --defined-only "$exe" | awk '$3=="llmcpu_mx_strip" {real++} $3=="__wrap_llmcpu_mx_strip" {wrap++}
    $3=="llmcpu_hint" {hint++} $3=="__wrap_llmcpu_hint" {observer++}
    END {if(real!=1 || wrap!=1 || hint!=1 || observer!=1) exit 1}'
sha256sum "$exe" "${archives[@]}" "$src/replay.cpp"
