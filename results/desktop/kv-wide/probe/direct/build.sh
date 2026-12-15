#!/usr/bin/env bash
# Derive an isolated two-process probe from the checked single-process kernel driver.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
out=$1
test ! -e "$out"
wide=$(realpath "$2")
export TMPDIR=${TMPDIR:-/dev/shm}
sha256sum -c "$d/../static.sha256" "$d/../source.sha256"
mkdir -p "$out"
(cd "$d" && sha256sum build.sh derive.py ../probe.cpp ../run.py ../source.sha256 ../static.sha256) > "$out/drivers.sha256"
cp "$wide" "$out/kvwide.cpp"
python3 -BS "$d/derive.py" > "$out/direct.cpp"
g=.deps/llama.cpp/ggml
lib=build/linux/llama
"${CXX:-g++}" -std=c++17 -O3 -DNDEBUG -march=x86-64-v3 -ffp-contract=off -DGGML_USE_CPU \
    -Wall -Wextra -Wno-maybe-uninitialized -Wno-uninitialized \
    -Isrc/desktop -I.deps/llama.cpp/include -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu" \
    "$out/direct.cpp" "$out/kvwide.cpp" -Wl,--wrap=llmcpu_kv_scores2 -Wl,--wrap=llmcpu_kv_values2 \
    -Wl,--start-group "$lib/src/libllama.a" "$lib/ggml/src/libggml-cpu.a" \
    "$lib/ggml/src/libggml.a" "$lib/ggml/src/libggml-base.a" -Wl,--end-group \
    -pthread -ldl -lm -lcrypto -o "$out/direct"
nm -g --defined-only "$out/direct" | awk '
  $NF~/^(__wrap_)?llmcpu_kv_(scores|values)2$/ || $NF~/^kvwide_(mode|counts)$/ {seen[$NF]++}
  END{if (length(seen)!=6) exit 1; for (name in seen) if(seen[name]!=1) exit 1}'
cmp "$wide" "$out/kvwide.cpp"
sha256sum -c "$d/../static.sha256" "$d/../source.sha256"
(cd "$d" && sha256sum -c -) <"$out/drivers.sha256"
(cd "$out" && sha256sum kvwide.cpp direct.cpp direct | tee binary.sha256)
