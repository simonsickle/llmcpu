#!/usr/bin/env bash
# Linux static CPU build. Run this script from the project root.
set -euo pipefail
test "$#" -ge 1 && test "$#" -le 2 || { echo 'usage: build.sh NEW-EXECUTABLE [BUILD-DIR]' >&2; exit 2; }
out=$1
bin=${2:-build/linux}
lib=$bin/llama
ggml=$lib/ggml/src
src=$(cd "$(dirname "$0")" && pwd)
test ! -e "$out" && test ! -L "$out" && test -d "$(dirname "$out")" || exit 2
# Reuse the exact checker object from CMake. No source generation or edits.
shopt -s nullglob globstar
obj=("$bin"/CMakeFiles/check-desktop-logits.dir/**/desktop_logits.cpp.o)
test "${#obj[@]}" = 1 || { echo 'need one check-desktop-logits object in the static build' >&2; exit 2; }
"${CXX:-c++}" -O2 -DNDEBUG -std=c++17 -Wall -Wextra -pthread -DGGML_USE_CPU \
    -I.deps/llama.cpp/ggml/include -Isrc/desktop "$src/routes.cpp" "${obj[0]}" \
    -Wl,--wrap=llmcpu_hint -Wl,--start-group "$lib/src/libllama.a" "$ggml/libggml.a" \
    "$ggml/libggml-cpu.a" "$ggml/libggml-base.a" -Wl,--end-group -ldl -lm -o "$out"
nm --defined-only "$out" | awk '$3=="llmcpu_hint" {real++} $3=="__wrap_llmcpu_hint" {wrap++}
    END {if(real != 1 || wrap != 1) exit 1}'
sha256sum "$out" "${obj[0]}" "$lib/src/libllama.a" "$ggml"/libggml{,-cpu,-base}.a
