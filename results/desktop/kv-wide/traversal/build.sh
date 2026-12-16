#!/usr/bin/env bash
# Existing CPU libraries, executable scratch under /dev/shm, no active model.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
out=$1
test ! -e "$out" && test ! -L "$out" || exit 2
export TMPDIR=/dev/shm PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
root=results/desktop/kv-wide
native="$root/stride/native"
static="$root/probe/static.sha256"
g=.deps/llama.cpp/ggml
lib=build/linux/llama
sha256sum -c --quiet "$d/inputs.sha256" "$static"
mkdir -p "$out/guards"
(cd "$d" && sha256sum inputs.sha256 build.sh bridge.cpp generate.py measure.py) >"$out/drivers.sha256"
python3 -BS "$native/prepare.py" "$out"
python3 -BS "$d/generate.py" "$out"
flags=(-O3 -DNDEBUG -DGGML_USE_CPU -Wall -Wextra -Wno-uninitialized -Wno-maybe-uninitialized
       -Isrc/desktop -I"$out" -I"$native" -I.deps/llama.cpp/include
       -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu")
g++ "${flags[@]}" -std=gnu++17 -msse4.2 -mf16c -mfma -mbmi2 -mavx -mavx2 \
    -DGGML_AVX -DGGML_AVX2 -DGGML_BMI2 -DGGML_F16C -DGGML_FMA -DGGML_SSE42 \
    -DGGML_SCHED_MAX_COPIES=4 -DGGML_USE_CPU_REPACK -DGGML_USE_LLAMAFILE \
    -c "$d/bridge.cpp" -o "$out/bridge.o"
g++ "${flags[@]}" -std=c++17 -march=x86-64-v3 -ffp-contract=off \
    "$out/stride.cpp" "$out/bridge.o" -Wl,--wrap=ggml_compute_forward_flash_attn_ext \
    -Wl,--start-group "$lib/src/libllama.a" "$lib/ggml/src/libggml-cpu.a" \
    "$lib/ggml/src/libggml.a" "$lib/ggml/src/libggml-base.a" -Wl,--end-group \
    -pthread -ldl -lm -lcrypto -o "$out/stride"
nm -g --defined-only "$out/stride" | awk '
  $NF~/^(__wrap_)?ggml_compute_forward_flash_attn_ext$/ || $NF~/^stride_(mode|counts|guard)$/ {seen[$NF]++}
  END{if(length(seen)!=5) exit 1;for(name in seen) if(seen[name]!=1) exit 1}'
objdump -d -C "$out/bridge.o" >"$out/disassembly.txt"
grep -qE 'vcvtph2ps.*zmm' "$out/disassembly.txt"
grep -qE 'vfmadd[0-9]+ps.*zmm' "$out/disassembly.txt"
test "$(grep -cE '^[0-9a-f]+ <.*tile48::update\(' "$out/disassembly.txt")" = 1
(cd "$out" && sha256sum stride.cpp guard.inc reducer.inc helpers.inc bridge.o stride >binary.sha256)
check() {
    local tag=$1 mode=$2
    shift 2
    env -i PATH="$PATH" "$@" "$out/stride" --guard "$mode" >"$out/guards/$tag.log" 2>&1 ||
        { tail -10 "$out/guards/$tag.log"; exit 1; }
    if [[ "$mode" == on ]];then
        grep -Fx 'PASS 36 worker chunks, 74880 FP32 per arm, 14 explicit declines' "$out/guards/$tag.log"
        grep -Fx 'PASS traversal adapter' "$out/guards/$tag.log"
    else
        grep -Fxq 'PASS traversal disabled' "$out/guards/$tag.log"
    fi
}
active=(LLMCPU_STRIDE_TEST=1 LLMCPU_KV512=1 LLMCPU_STOCK=0 LLMCPU_AVX512=512)
check absent off
check positive on "${active[@]}"
for opt in STRIDE_TEST=0 STRIDE_TEST=01 KV512=0 GROUPED_KV=1 AVX512=0 AVX512=256 VNNI=0 STOCK=1 NO_F32=1;do
    check "$opt" off "${active[@]}" "LLMCPU_$opt"
done
sha256sum -c --quiet "$d/inputs.sha256" "$static"
(cd "$d" && sha256sum -c --quiet -) <"$out/drivers.sha256"
(cd "$out" && sha256sum guards/*.log >guards.sha256 &&
    sha256sum -c --quiet binary.sha256 guards.sha256 &&
    sha256sum drivers.sha256 binary.sha256 guards.sha256 >seal.sha256 &&
    sha256sum seal.sha256)
python3 -BS "$d/measure.py" preflight --work "$out" --seal "$(sha256sum "$out/seal.sha256"|cut -d' ' -f1)"
