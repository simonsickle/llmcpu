#!/usr/bin/env bash
# Run from a matching llmcpu source root with a fresh output path.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
work=$1
lib=build/linux/llama
g=.deps/llama.cpp/ggml
test ! -e "$work"
mkdir -p "$work"
sha256sum "$d/unit.cpp" "$d/paired_attention.inc" "$lib/ggml/src/libggml-cpu.a" >"$work/sources.sha256"
g++ -Wall -Wextra -O3 -DNDEBUG -DGGML_USE_CPU -std=c++17 -march=x86-64-v3 \
    -Isrc/desktop -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu" "$d/unit.cpp" \
    -Wl,--start-group "$lib/src/libllama.a" "$lib/ggml/src/libggml-cpu.a" "$lib/ggml/src/libggml.a" \
    "$lib/ggml/src/libggml-base.a" -Wl,--end-group -pthread -ldl -lm -o "$work/check"
sha256sum "$work/check" >"$work/binary.sha256"
test_path() {
    local name=$1 count=$2;shift 2
    env -i PATH="$PATH" LLMCPU_TRACE=1 "$@" "$work/check" >"$work/$name.log" 2>&1 || { tail -12 "$work/$name.log"; exit 1; }
    grep -F "Paired KV matched all 33 chunks, $count used AVX-512." "$work/$name.log"
    test "$(grep -Fc 'llmcpu paired KV AVX-512' "$work/$name.log")" = "$((count >0))"
}
test_path default 0
test_path enabled 12 LLMCPU_KV512=1
test_path other 0 LLMCPU_KV512=01
for control in VNNI=0 AVX512=0 AVX512=256 STOCK=1 NO_F32=1;do
    test_path "$control" 0 LLMCPU_KV512=1 "LLMCPU_$control"
done
sha256sum -c "$work/sources.sha256" "$work/binary.sha256"
