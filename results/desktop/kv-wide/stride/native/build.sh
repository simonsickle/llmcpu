#!/usr/bin/env bash
# Linux GCC on the reference repository's pre-existing build/linux archives.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
out=$1
test ! -e "$out" && test ! -L "$out" || exit 2
export TMPDIR=/dev/shm PYTHONDONTWRITEBYTECODE=1
g=.deps/llama.cpp/ggml
lib=build/linux/llama
receipt=results/desktop/kv-wide/probe/static.sha256
sha256sum --quiet -c "$receipt"
mkdir -p "$out/guards"
(cd "$d" && sha256sum tiles.inc prepare.py bench.cpp build.sh report.py) >"$out/drivers.sha256"
sha256sum src/desktop/{kv512.inc,grouped_attention.inc,cpu.hpp} "$g/include/"{ggml.h,ggml-cpu.h} \
 "$g/src/ggml-cpu/"{ggml-cpu-impl.h,ops.h,vec.h,simd-mappings.h} "$receipt" >"$out/inputs.sha256"
python3 -BS "$d/prepare.py" "$out"
g++ --version >"$out/compiler.log"
g++ -O3 -DNDEBUG -std=gnu++17 -DGGML_USE_CPU -Wall -Wextra \
    -Wno-uninitialized -Wno-maybe-uninitialized -Isrc/desktop -I"$d" -I"$out" \
    -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu" \
    -msse4.2 -mf16c -mfma -mbmi2 -mavx -mavx2 \
    -DGGML_AVX -DGGML_AVX2 -DGGML_BMI2 -DGGML_F16C -DGGML_FMA -DGGML_SSE42 \
    -DGGML_SCHED_MAX_COPIES=4 -DGGML_USE_CPU_REPACK -DGGML_USE_LLAMAFILE \
    -c "$d/bench.cpp" -o "$out/bench.o"
g++ "$out/bench.o" -Wl,--start-group "$lib/src/libllama.a" "$lib/ggml/src/libggml-cpu.a" \
    "$lib/ggml/src/libggml.a" "$lib/ggml/src/libggml-base.a" -Wl,--end-group \
    -pthread -ldl -lm -lcrypto -o "$out/bench"
objdump -d -C "$out/bench.o" >"$out/disassembly.txt"
grep -qE 'vcvtph2ps.*zmm' "$out/disassembly.txt"
grep -qE 'vfmadd[0-9]+ps.*zmm' "$out/disassembly.txt"
test "$(grep -cE '^[0-9a-f]+ <.*tile48::update\(' "$out/disassembly.txt")" = 1
(cd "$out" && sha256sum helpers.inc bench.o bench disassembly.txt compiler.log >binary.sha256)
check() {
    local name=$1 mode=$2
    shift 2
    env -i PATH="$PATH" "$@" "$out/bench" "$mode" >"$out/guards/$name.log" 2>&1 ||
        { tail -10 "$out/guards/$name.log"; exit 1; }
    if [[ "$mode" == --guard ]];then
        grep -Fx 'PASS 36 worker chunks, 74880 FP32 per arm, 14 explicit declines' "$out/guards/$name.log"
    else
        grep -Fxq 'PASS unavailable' "$out/guards/$name.log"
    fi
}
active=(LLMCPU_KV512=1 LLMCPU_STOCK=0 LLMCPU_AVX512=512)
check absent --off
check selected --guard "${active[@]}"
for opt in KV512=0 KV512=01 KV512=true AVX512=0 AVX512=256 VNNI=0 STOCK=1 NO_F32=1;do
    check "$opt" --off "${active[@]}" "LLMCPU_$opt"
done
(cd "$out" && sha256sum guards/*.log >guards.sha256 && sha256sum --quiet -c binary.sha256)
sha256sum --quiet -c "$out/inputs.sha256" "$receipt"
(cd "$d" && sha256sum --quiet -c -) <"$out/drivers.sha256"
echo 'Verified build and guard controls'
