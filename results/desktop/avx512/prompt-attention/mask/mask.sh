#!/usr/bin/env bash
# From the project root, pass the candidate export, Linux build and fresh output directory.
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
sha256sum "$d/mask.cpp" "$d/mask.sh" "$src/src/desktop/fa512.inc" "$src/src/desktop/CMakeLists.txt" \
    "$g/src/ggml-cpu/vec.h" "$g/src/ggml-cpu/ops.cpp" "${archives[@]}" >"$out/inputs.sha256"
g++ -O3 -DNDEBUG -std=c++17 -march=x86-64-v3 -DGGML_USE_CPU -DGGML_SCHED_MAX_COPIES=4 \
    -I"$src/src/desktop" -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu" "$d/mask.cpp" \
    -Wl,-z,noexecstack -Wl,--start-group "${archives[@]}" -Wl,--end-group -pthread -ldl -lm -o "$out/mask"
sha256sum "$out/mask" >>"$out/inputs.sha256"
env -i PATH="$PATH" LC_ALL=C LLMCPU_STOCK=0 LLMCPU_TRACE=1 LLMCPU_FA512=1 LLMCPU_FA512_MASK=1 \
    "$out/mask" >"$out/run.log" 2>&1 || { cat "$out/run.log"; exit 1; }
cat "$out/run.log"
test "$(grep -Fxc 'llmcpu tiled attention mask AVX-512' "$out/run.log")" = 1
grep -Fxq 'PASS 8388608 half encodings across lanes and backgrounds, unchanged MXCSR' "$out/run.log"
grep -Fxq 'PASS 34304 guarded tiles at four strides and 1 to 64 rows' "$out/run.log"
grep -Fxq 'PASS 1064960 FP32 additions at four rounding modes, both denormal settings' "$out/run.log"
sha256sum -c --quiet "$out/inputs.sha256"
(cd "$out" && sha256sum inputs.sha256 run.log >receipts.sha256)
echo "PASS mask classification and addition"
