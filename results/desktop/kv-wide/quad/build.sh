#!/usr/bin/env bash
# Run from the repository root, with the original fixed Linux library receipts.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
out=$1
test ! -e "$out" && test ! -L "$out" || exit 2
export TMPDIR=/dev/shm PYTHONDONTWRITEBYTECODE=1
p=results/desktop/kv-wide/probe
g=.deps/llama.cpp/ggml
lib=build/linux/llama
sha256sum -c "$d/inputs.sha256" "$p/static.sha256"
mkdir -p "$out/guards"
(cd "$d" && sha256sum inputs.sha256 build.sh kernel.inc bridge.cpp guard.inc generate.py) >"$out/drivers.sha256"
python3 -BS "$d/generate.py" "$out"
flags=(-O3 -DNDEBUG -DGGML_USE_CPU -Wall -Wextra -Wno-uninitialized -Wno-maybe-uninitialized
       -Isrc/desktop -I"$out" -I.deps/llama.cpp/include -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu")
# Match the operator compile unit for the online softmax and b13171 reducer.
g++ "${flags[@]}" -std=gnu++17 -msse4.2 -mf16c -mfma -mbmi2 -mavx -mavx2 \
    -DGGML_AVX -DGGML_AVX2 -DGGML_BMI2 -DGGML_F16C -DGGML_FMA -DGGML_SSE42 \
    -DGGML_SCHED_MAX_COPIES=4 -DGGML_USE_CPU_REPACK -DGGML_USE_LLAMAFILE \
    -c "$d/bridge.cpp" -o "$out/bridge.o"
g++ "${flags[@]}" -std=c++17 -march=x86-64-v3 -ffp-contract=off \
    "$out/quad.cpp" "$out/bridge.o" build/kvwide65/kvwide.o \
    -Wl,--wrap=ggml_compute_forward_flash_attn_ext -Wl,--wrap=llmcpu_kv_scores2 -Wl,--wrap=llmcpu_kv_values2 \
    -Wl,--start-group "$lib/src/libllama.a" "$lib/ggml/src/libggml-cpu.a" \
    "$lib/ggml/src/libggml.a" "$lib/ggml/src/libggml-base.a" -Wl,--end-group \
    -pthread -ldl -lm -lcrypto -o "$out/quad"
nm -g --defined-only "$out/quad" | awk '
  $NF~/^(__wrap_)?llmcpu_kv_(scores|values)2$/ || $NF~/^kvwide_(mode|counts)$/ ||
  $NF~/^(__wrap_)?ggml_compute_forward_flash_attn_ext$/ || $NF~/^quad_(mode|counts|guard)$/ {seen[$NF]++}
  END{if(length(seen)!=11) exit 1;for(name in seen) if(seen[name]!=1) exit 1}'
objdump -d -C "$out/bridge.o" >"$out/disassembly.txt"
grep -qE 'vcvtph2ps.*zmm' "$out/disassembly.txt"
grep -qE 'vfmadd[0-9]+ps.*zmm' "$out/disassembly.txt"
(cd "$out" && sha256sum quad.cpp reducer.inc bridge.o quad >binary.sha256)
check() {
    local tag=$1 mode=$2
    shift 2
    env -i PATH="$PATH" "$@" "$out/quad" --guard "$mode" >"$out/guards/$tag.log" 2>&1 ||
        { tail -12 "$out/guards/$tag.log"; exit 2; }
    if [[ "$mode" == on ]]; then
        grep -Fx 'PASS four-head attention 12 layouts and masks, 36 chunks, 149760 FP32 per arm, 254192 rows' \
            "$out/guards/$tag.log"
    else
        grep -Fx 'PASS four-head dispatch disabled' "$out/guards/$tag.log"
    fi
}
active=(LLMCPU_QUAD_TEST=1 LLMCPU_KV512=1 LLMCPU_GROUPED_KV=1 LLMCPU_AVX512=512 LLMCPU_STOCK=0)
check absent off
check positive on "${active[@]}"
for control in QUAD_TEST=0 QUAD_TEST=01 KV512=0 GROUPED_KV=0 AVX512=0 AVX512=256 VNNI=0 STOCK=1 NO_F32=1;do
    check "$control" off "${active[@]}" "LLMCPU_$control"
done
sha256sum -c "$d/inputs.sha256" "$p/static.sha256"
(cd "$d" && sha256sum -c -) <"$out/drivers.sha256"
(cd "$out" && sha256sum -c binary.sha256 && sha256sum guards/*.log >guards.sha256 && cat binary.sha256)
