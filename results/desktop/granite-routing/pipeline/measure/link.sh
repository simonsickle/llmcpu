#!/usr/bin/env bash
# Run at repo root after build/fused65v3 passed all guard cases with CHECKER=0.
set -euo pipefail
out=$1
d=$(cd "$(dirname "$0")/../v3" && pwd)
test ! -e "$out/check-desktop-logits"
export TMPDIR=${TMPDIR:-/dev/shm}
(cd "$out" && sha256sum -c evidence.sha256)
(cd "$d" && sha256sum -c -) <"$out/driver.sha256"
sha256sum -c "$d/static.sha256" "$d/source.sha256" "$out/units.sha256"
g=.deps/llama.cpp/ggml
lib=build/linux/llama
"${CXX:-g++}" -std=c++17 -DGGML_USE_CPU -I".deps/llama.cpp/src" -I".deps/llama.cpp/include" \
    -I"$g/include" -O3 -DNDEBUG tests/desktop_logits.cpp "$out/matmul.o" "$out/dispatch.o" \
    -Wl,--start-group "$lib/src/libllama.a" "$lib/ggml/src/libggml-cpu.a" "$lib/ggml/src/libggml.a" \
    "$lib/ggml/src/libggml-base.a" -Wl,--end-group -pthread -ldl -lm -o "$out/check-desktop-logits"
(cd "$out" && sha256sum check-desktop-logits > checker.sha256)
