#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
out=$1
test ! -e "$out"
mkdir -p "$out"
export TMPDIR=${TMPDIR:-/dev/shm}
lib=build/linux/llama
libs=("$lib/src/libllama.a" "$lib/ggml/src/libggml-cpu.a" "$lib/ggml/src/libggml.a" "$lib/ggml/src/libggml-base.a")
(cd "$d" && sha256sum kvwide.cpp guard.cpp check.sh) >"$out/drivers.sha256"
sha256sum "${libs[@]}" src/desktop/{cpu.hpp,grouped_attention.inc,kquants.S,dispatch.cpp} >"$out/inputs.sha256"
opts=(-O3 -march=x86-64-v3 -ffp-contract=off -std=c++17 -Wall -Wextra -Werror -Isrc/desktop)
g++ "${opts[@]}" -Wno-maybe-uninitialized -Wno-uninitialized -c "$d/kvwide.cpp" -o "$out/kvwide.o"
g++ "${opts[@]}" "$d/guard.cpp" "$out/kvwide.o" -Wl,--wrap=llmcpu_kv_scores2 -Wl,--wrap=llmcpu_kv_values2 \
    -Wl,--start-group "${libs[@]}" -Wl,--end-group -pthread -ldl -lm -o "$out/guard"
objdump -Cd -M intel "$out/kvwide.o" >"$out/dump.log"
test "$(grep -Ec 'vcvtph2ps zmm' "$out/dump.log")" -ge 16
(cd "$out" && sha256sum guard kvwide.o dump.log >binary.sha256)
check() {
    local name=$1 expected=$2
    shift 2
    env -i PATH="$PATH" LLMCPU_STOCK=0 LLMCPU_KV512=1 LLMCPU_GROUPED_KV=1 "$@" "$out/guard" "$expected" >"$out/$name.log"
    grep '^PASS ' "$out/$name.log"
}
check base on
for opt in STOCK=1 GROUPED_KV=0 GROUPED_KV=01 KV512=0 KV512=01 AVX512=0 AVX512=256 VNNI=0 NO_F32=1; do
    check "$opt" off "LLMCPU_$opt"
done
env -i PATH="$PATH" "$out/guard" off | tee "$out/absent.log"
sha256sum --quiet -c "$out/inputs.sha256"
(cd "$d" && sha256sum --quiet -c -) <"$out/drivers.sha256"
(cd "$out" && sha256sum --quiet -c binary.sha256)
