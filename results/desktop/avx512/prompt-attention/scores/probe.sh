#!/usr/bin/env bash
# From the checkout root pass the candidate source export, Linux control
# build, a fresh output directory and either gcc or clang.
set -euo pipefail
export LC_ALL=C
s=$1
build=$2
out=$3
d=$(cd "$(dirname "$0")" && pwd)
g=.deps/llama.cpp/ggml
lib="$build/llama/ggml/src"
archives=("$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a")
args=(-O3 -DNDEBUG -std=c++17 -DGGML_USE_CPU -DGGML_SCHED_MAX_COPIES=4
      -I"$s/src/desktop" -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu")
case "$4" in
    gcc) compiler=(g++); args+=(-march=x86-64-v3);;
    clang)
        z=$(python3 -B -c 'from pathlib import Path; import ziglang; print(Path(ziglang.__file__).parent)')
        compiler=("$z/zig" cc)
        args+=(-target x86_64-linux-gnu -mcpu=x86_64_v3 -nostdinc -nostdinc++
               -isystem /usr/include/c++/14 -isystem /usr/include/x86_64-linux-gnu/c++/14
               -isystem "$z/lib/include" -isystem /usr/include/x86_64-linux-gnu -isystem /usr/include)
        ;;
    *) exit 2;;
esac
mkdir "$out"
sha256sum "$d"/{probe.cpp,probe.sh} \
    "$s"/src/desktop/{CMakeLists.txt,fa512.inc,fa512_external.h,fa512_math.inc,fa512_scores.inc,fa512_max.inc,fa512_softmax.inc} \
    "$g"/src/{ggml-impl.h,ggml-cpu/ops.cpp,ggml-cpu/vec.cpp,ggml-cpu/vec.h} \
    "${archives[@]}" >"$out/inputs.sha256"
(
    set -x
    "${compiler[@]}" --version
    "${compiler[@]}" "${args[@]}" -c "$d/probe.cpp" -o "$out/probe.o"
    g++ "$out/probe.o" -Wl,-z,noexecstack -Wl,--start-group "${archives[@]}" \
        -Wl,--end-group -pthread -ldl -lm -o "$out/probe"
) >"$out/compiler.log" 2>&1
sha256sum "$out/probe.o" "$out/probe" >>"$out/inputs.sha256"
base=(env -i PATH="$PATH" LC_ALL=C LLMCPU_STOCK=0 LLMCPU_TRACE=1 LLMCPU_FA512=1)
(
    "${base[@]}" "$out/probe" --disabled
    "${base[@]}" LLMCPU_FA512_SCORES=0 "$out/probe" --disabled
    "${base[@]}" LLMCPU_FA512_SCORES=01 "$out/probe" --disabled
    "${base[@]}" LLMCPU_FA512_SCORES=1 "$out/probe"
) >"$out/run.log" 2>&1
cat "$out/run.log"
test "$(grep -Fxc 'PASS disabled selector' "$out/run.log")" = 3
test "$(grep -Fxc 'llmcpu tiled attention AVX-512' "$out/run.log")" = 1
test "$(grep -Fxc 'llmcpu tiled attention scores AVX-512' "$out/run.log")" = 1
grep -Fxq 'PASS 4096 guarded tiles, 8519680 FP32 scores, 1 through 64 rows, 16 pointer offsets' "$out/run.log"
grep -Fxq 'PASS 2048 finite tiles, 1024 nonfinite replays and 1024 overflow cases' "$out/run.log"
grep -Fxq 'PASS MXCSR, four rounding modes, all FTZ/DAZ modes and six unmasked exception guards' "$out/run.log"
sha256sum -c --quiet "$out/inputs.sha256"
(cd "$out" && sha256sum compiler.log inputs.sha256 run.log >receipts.sha256)
echo "PASS $4 score probe"
