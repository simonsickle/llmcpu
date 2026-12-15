#!/usr/bin/env bash
# Run in the matching llmcpu checkout. No model inference or CMake regeneration.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
out=$1
lib=build/linux/llama
ggml=.deps/llama.cpp/ggml
test ! -e "$out"
sha256sum -c "$d/source.sha256"
mkdir -p "$out"
libs=("$lib/src/libllama.a" "$lib/ggml/src/libggml-cpu.a" "$lib/ggml/src/libggml.a" "$lib/ggml/src/libggml-base.a")
sha256sum "$d"/{source.sha256,q8single.hpp,model.cpp,guard.cpp,build.sh,guard.sh,run.py} > "$out/driver.sha256"
sha256sum "${libs[@]}" > "$out/static.sha256"
flags=(-std=c++17 -O3 -march=x86-64-v3 -DNDEBUG -DGGML_USE_CPU -Wall -Wextra -Wno-unused-function
       -I"src/desktop" -I".deps/llama.cpp/include" -I"$ggml/include" -I"$ggml/src" -I"$ggml/src/ggml-cpu")
ld=(-Wl,--start-group "${libs[@]}" -Wl,--end-group -pthread -ldl -lm -lcrypto)
"${CXX:-g++}" "${flags[@]}" "$d/guard.cpp" "${ld[@]}" -o "$out/guard"
for kind in trace time; do
    wrap=(llmcpu_dense_packed)
    level=0
    if [[ "$kind" = trace ]]; then
        level=1
        wrap+=(llmcpu_prepare_rows512 llmcpu_rows8_1)
    fi
    opts=()
    for fn in "${wrap[@]}"; do opts+=("-Wl,--wrap=$fn"); done
    "${CXX:-g++}" "${flags[@]}" "-DTRACE62=$level" "$d/model.cpp" "${opts[@]}" "${ld[@]}" -o "$out/$kind"
    nm -g --defined-only "$out/$kind" | awk '{print $NF}' > "$out/$kind.symbols"
    for symbol in "${wrap[@]}"; do
        grep -Fxq "$symbol" "$out/$kind.symbols"
        grep -Fxq "__wrap_$symbol" "$out/$kind.symbols"
    done
done
if grep -Eq '^__wrap_llmcpu_(prepare_rows512|rows8_1)' "$out/time.symbols"; then exit 1; fi
sha256sum -c "$out/static.sha256" "$out/driver.sha256"
(cd "$out" && sha256sum guard trace time > binaries.sha256 && sha256sum -c binaries.sha256)
