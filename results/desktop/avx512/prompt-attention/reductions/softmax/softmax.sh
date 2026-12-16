#!/usr/bin/env bash
# Pass the candidate source export, the reference Linux build and a fresh output directory.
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
sha256sum "$d/probe.cpp" "$d/softmax.sh" "$src"/src/desktop/{fa512.inc,fa512_softmax.inc,fa512_math.inc,fa512_external.h,CMakeLists.txt} \
    "$g/src/ggml-cpu/vec.cpp" "$g/src/ggml-cpu/vec.h" "$g/src/ggml-cpu/ops.cpp" "${archives[@]}" >"$out/inputs.sha256"
g++ -O3 -DNDEBUG -std=c++17 -march=x86-64-v3 -DGGML_USE_CPU -DGGML_SCHED_MAX_COPIES=4 \
    -I"$src/src/desktop" -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu" "$d/probe.cpp" \
    -Wl,-z,noexecstack -Wl,--start-group "${archives[@]}" -Wl,--end-group -pthread -ldl -lm -o "$out/softmax"
sha256sum "$out/softmax" >>"$out/inputs.sha256"
env -i PATH="$PATH" LC_ALL=C LLMCPU_STOCK=0 LLMCPU_TRACE=1 LLMCPU_FA512=1 LLMCPU_FA512_SOFTMAX=1 \
    "$out/softmax" >"$out/run.log" 2>&1 || { cat "$out/run.log"; exit 1; }
cat "$out/run.log"
test "$(grep -Fxc 'llmcpu tiled attention softmax AVX-512' "$out/run.log")" = 1
grep -Fxq 'PASS 1148432 rows, 73499648 FP32 values, 1148432 FP64 sums, matching MXCSR' "$out/run.log"
grep -Fxq 'PASS all FP16 encodings, 32 edge cases, 65 causal masks and 4096 finite rows per mode' "$out/run.log"
grep -Fxq 'PASS four rounding modes with all four FTZ/DAZ combinations and 16 pointer offsets' "$out/run.log"
sha256sum -c --quiet "$out/inputs.sha256"
(cd "$out" && sha256sum inputs.sha256 run.log >receipts.sha256)
echo "PASS comparison against b13171 ggml_vec_soft_max_f32"
