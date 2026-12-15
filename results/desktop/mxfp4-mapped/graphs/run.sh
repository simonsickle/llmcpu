#!/bin/bash
# Run from a checkout after applying candidate.patch and building its GGML archives.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
root=$PWD
src=$root/src/desktop
build=$1
out=$2
ggml=$root/.deps/llama.cpp/ggml
lib=$build/llama/ggml/src
python3 -BS "$d/audit.py" --candidate "$root"
mkdir "$out"
flags=(-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wno-unused-function -march=x86-64-v3
       "-I$src" "-I$ggml/include" "-I$ggml/src" "-I$ggml/src/ggml-cpu")
libs=(-Wl,--start-group "$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a" -Wl,--end-group -ldl -lm -pthread)
g++ "${flags[@]}" "$d/graph.cpp" "${libs[@]}" -o "$out/graph"
g++ "${flags[@]}" "$d/check.cpp" "${libs[@]}" -o "$out/check"
run=(taskset -c 0,2,4 env -i PATH="$PATH" LLMCPU_TRACE=1 LLMCPU_TEST_MX_MAPPED=1)
{
    "${run[@]}" LLMCPU_STOCK=0 LLMCPU_MX_MAPPED=1 "$out/check"
    "${run[@]}" LLMCPU_STOCK=0 LLMCPU_MX_MAPPED=1 "$out/graph" 1
    "${run[@]}" LLMCPU_STOCK=0 "$out/graph" 0
    "${run[@]}" LLMCPU_STOCK=0 LLMCPU_AVX512=0 LLMCPU_MX_MAPPED=1 "$out/graph" 0
    "${run[@]}" LLMCPU_STOCK=1 LLMCPU_MX_MAPPED=1 "$out/graph" 0
} > "$out/graph.log" 2>&1
python3 -BS "$d/audit.py" --log "$out/graph.log"
