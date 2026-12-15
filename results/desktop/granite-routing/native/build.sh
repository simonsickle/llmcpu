#!/usr/bin/env bash
# Run from llmcpu root with the candidate export and the matching CMake tree.
set -euo pipefail
s=$(cd "$1" && pwd)
b=$(cd "$2" && pwd)
g=$3
d=$(cd "$(dirname "$0")" && pwd)
lib="$b/llama/ggml/src"
ggml="$PWD/.deps/llama.cpp/ggml"
test ! -e "$g"
mkdir -p "$g"
incs=("-I$s/src/desktop" "-I$ggml/include" "-I$ggml/src" "-I$ggml/src/ggml-cpu")
libs=("$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a")
sha256sum "$s"/src/desktop/{granite_rows.inc,dispatch.cpp,rows.h,routes.hpp} \
    "$d"/{build.sh,guard.cpp,check.sh} "${libs[@]}" > "$g/inputs.sha256"
"${CXX:-g++}" -std=c++17 -O3 -DNDEBUG -march=x86-64-v3 -Wall -Wextra -Wno-unused-function \
    "${incs[@]}" "$d/guard.cpp" -Wl,--start-group "${libs[@]}" -Wl,--end-group \
    -ldl -lm -pthread -o "$g/guard"
sha256sum -c "$g/inputs.sha256"
sha256sum "$g/guard" > "$g/guard.sha256"
