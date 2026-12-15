#!/usr/bin/env bash
# Run from the repository root with a patched source tree and its static build.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
src=$(cd "$1" && pwd)
build=$(cd "$2" && pwd)
lib="$build/llama/ggml/src"
out=$3
ggml="$PWD/.deps/llama.cpp/ggml"
(cd "$src" && sha256sum -c "$d/candidate.sha256")
mkdir -p "$out"
flags=(-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wno-unused-function -march=x86-64-v3
       "-I$src/src/desktop" "-I$ggml/include" "-I$ggml/src" "-I$ggml/src/ggml-cpu")
libs=(-Wl,--start-group "$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a" -Wl,--end-group -ldl -lm -pthread)
if [[ ${4:-both} != model ]]; then
    test ! -e "$out/guard"
    g++ "${flags[@]}" "$d/guard.cpp" -Wl,--wrap=llmcpu_q8_tail512 "${libs[@]}" -o "$out/guard"
    sha256sum "$out/guard"
fi
if [[ ${4:-both} != guard ]]; then
    test ! -e "$out/model"
    g++ "${flags[@]}" -DGGML_USE_CPU -I"$PWD/.deps/llama.cpp/include" "$d/model.cpp" \
        -Wl,--wrap=llmcpu_q8_tail512 -Wl,--wrap=llmcpu_use_q8_tail -Wl,--wrap=llmcpu_dense_tensor \
        "$build/llama/src/libllama.a" "${libs[@]}" -lcrypto -o "$out/model"
    sha256sum "$out/model"
fi
