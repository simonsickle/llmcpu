#!/usr/bin/env bash
# From llmcpu root. A private model-free executable with the original stride linkage.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
out=$1
test ! -e "$out" && test ! -L "$out" || exit 2
export TMPDIR=${TMPDIR:-/dev/shm} PYTHONDONTWRITEBYTECODE=1
g=.deps/llama.cpp/ggml
lib=build/linux/llama
study=results/desktop/kv-wide
static=$study/probe/static.sha256
inputs=$study/stride/receipts/inputs.sha256
echo "f72985f6f1418e1ac89df6b0d994e33e3c349164bce0fe7a39a20f32c5c9d9b8  $inputs" | sha256sum -c -
sha256sum -c --quiet "$inputs" "$static"
mkdir -p "$out/guards"
(cd "$d" && sha256sum prepare.py look.inc guard.inc report.py build.sh) > "$out/drivers.sha256"
sha256sum "$study/stride/native/bench.cpp" "$inputs" "$static" > "$out/ancestry.sha256"
python3 -BS "$d/prepare.py" "$out"
g++ --version > "$out/compiler.log"
g++ -O3 -DNDEBUG -std=gnu++17 -DGGML_USE_CPU -Wall -Wextra \
    -Wno-uninitialized -Wno-maybe-uninitialized -I"$out" -I"$d" -Isrc/desktop \
    -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu" \
    -msse4.2 -mf16c -mfma -mbmi2 -mavx -mavx2 \
    -DGGML_AVX -DGGML_AVX2 -DGGML_BMI2 -DGGML_F16C -DGGML_FMA -DGGML_SSE42 \
    -DGGML_SCHED_MAX_COPIES=4 -DGGML_USE_CPU_REPACK -DGGML_USE_LLAMAFILE \
    -c "$out/bench.cpp" -o "$out/bench.o"
g++ "$out/bench.o" -Wl,--start-group "$lib/src/libllama.a" "$lib/ggml/src/libggml-cpu.a" \
    "$lib/ggml/src/libggml.a" "$lib/ggml/src/libggml-base.a" -Wl,--end-group \
    -pthread -ldl -lm -lcrypto -o "$out/bench"
objdump -d -C "$out/bench.o" > "$out/disassembly.txt"
for op in 'vcvtph2ps.*zmm' 'vfmadd[0-9]+ps.*zmm' 'prefetcht0' 'look::batched<false>' 'look::batched<true>';do
    grep -Eq "$op" "$out/disassembly.txt"
done
(cd "$out" && sha256sum bench.cpp wide.inc plain_hints.inc helpers.inc bench.o bench disassembly.txt compiler.log >binary.sha256)
check() {
    local name=$1 mode=$2
    shift 2
    env -i PATH="$PATH" "$@" "$out/bench" "$mode" >"$out/guards/$name.log" 2>&1 ||
        { tail -10 "$out/guards/$name.log"; exit 1; }
    if [[ "$mode" == --guard ]];then
        grep -Fx 'PASS scalar oracle 23520 scores and 122880 value coordinates per arm' "$out/guards/$name.log"
        grep -Fx 'PASS 48 worker chunks, 99840 FP32 per arm, 24 explicit declines' "$out/guards/$name.log"
    else
        grep -Fxq 'PASS unavailable' "$out/guards/$name.log"
    fi
}
active=(LLMCPU_KV512=1 LLMCPU_STOCK=0 LLMCPU_AVX512=512)
check absent --off
check selected --guard "${active[@]}"
for opt in KV512=0 KV512=01 KV512=true AVX512=0 AVX512=256 VNNI=0 STOCK=1 NO_F32=1; do
    check "$opt" --off "${active[@]}" "LLMCPU_$opt"
done
(cd "$out" && sha256sum guards/*.log >guards.sha256 && sha256sum --quiet -c binary.sha256)
sha256sum -c --quiet "$out/ancestry.sha256" "$inputs" "$static"
(cd "$d" && sha256sum --quiet -c -) < "$out/drivers.sha256"
echo 'Verified build, value oracle and controls'
