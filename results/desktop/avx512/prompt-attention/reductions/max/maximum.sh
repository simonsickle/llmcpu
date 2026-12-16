#!/usr/bin/env bash
# From the checkout root use the candidate source export, Linux build and an unused output directory.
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
sha256sum "$d/maximum.cpp" "$d/maximum.sh" "$src"/src/desktop/{fa512.inc,fa512_max.inc,fa512_math.inc,fa512_external.h,CMakeLists.txt} \
    "$g/src/ggml-impl.h" "$g/src/ggml-cpu/vec.h" "$g/src/ggml-cpu/ops.cpp" "${archives[@]}" >"$out/inputs.sha256"
g++ -O3 -DNDEBUG -std=c++17 -march=x86-64-v3 -DGGML_USE_CPU -DGGML_SCHED_MAX_COPIES=4 \
    -I"$src/src/desktop" -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu" "$d/maximum.cpp" \
    -Wl,-z,noexecstack -Wl,--start-group "${archives[@]}" -Wl,--end-group -pthread -ldl -lm -o "$out/maximum"
sha256sum "$out/maximum" >>"$out/inputs.sha256"
env -i PATH="$PATH" LC_ALL=C LLMCPU_STOCK=0 LLMCPU_TRACE=1 LLMCPU_FA512=1 LLMCPU_FA512_MAX=1 \
    "$out/maximum" >"$out/run.log" 2>&1 || { cat "$out/run.log"; exit 1; }
cat "$out/run.log"
test "$(grep -Fxc 'llmcpu tiled attention max AVX-512' "$out/run.log")" = 1
grep -Fxq 'PASS 2097152 rows, 64 columns, both signs, all exponents, four significands' "$out/run.log"
grep -Fxq 'PASS 2048 guarded tiles, 66560 mixed rows, original results and MXCSR' "$out/run.log"
grep -Fxq 'PASS four rounding modes and four DAZ/FTZ combinations' "$out/run.log"
sha256sum -c --quiet "$out/inputs.sha256"
(cd "$out" && sha256sum inputs.sha256 run.log >receipts.sha256)
echo "PASS guarded comparison against b13171 ggml_vec_max_f32"
