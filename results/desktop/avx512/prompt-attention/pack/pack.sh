#!/usr/bin/env bash
# Run at the project root. Supply the source export, its normal build and a fresh directory.
set -euo pipefail
export LC_ALL=C
src=$1
build=$2
out=$3
d=$(cd "$(dirname "$0")" && pwd)
g=.deps/llama.cpp/ggml
lib="$build/llama/ggml/src"
archives=("$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a")
mkdir "$out"
sha256sum "$d/pack.cpp" "$d/pack.sh" "$src/src/desktop/fa512.inc" "$g/src/ggml-cpu/simd-mappings.h" \
    "$g/src/ggml-cpu/ggml-cpu.c" "${archives[@]}" >"$out/inputs.sha256"
g++ -O2 -DNDEBUG -std=c++17 -march=x86-64-v3 -DGGML_USE_CPU -DGGML_SCHED_MAX_COPIES=4 \
    -I"$src/src/desktop" -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu" "$d/pack.cpp" \
    -Wl,-z,noexecstack -Wl,--start-group "${archives[@]}" -Wl,--end-group -pthread -ldl -lm -o "$out/pack"
sha256sum "$out/pack" >>"$out/inputs.sha256"
env -i PATH="$PATH" LC_ALL=C LLMCPU_STOCK=0 LLMCPU_TRACE=1 LLMCPU_FA512=1 LLMCPU_FA512_PACK=1 \
    "$out/pack" >"$out/run.log" 2>&1 || { cat "$out/run.log"; exit 1; }
cat "$out/run.log"
test "$(grep -Fxc 'llmcpu tiled attention K pack AVX-512' "$out/run.log")" = 1
for stride in 256 274 2048 2058; do
    grep -Fxq "PASS $stride byte stride, 65536 patterns, unchanged guards and MXCSR" "$out/run.log"
done
sha256sum -c --quiet "$out/inputs.sha256"
(cd "$out" && sha256sum inputs.sha256 run.log >receipts.sha256)
echo "PASS 262144 transposed elements"
