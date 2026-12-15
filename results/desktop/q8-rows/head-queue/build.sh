#!/usr/bin/env bash
# From llmcpu root. One executable, shared by the guard, replay and timing phases.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
out=$1
test ! -e "$out"
export TMPDIR=${TMPDIR:-/dev/shm}
sha256sum -c "$d/source.sha256" "$d/static.sha256"
mkdir -p "$out"
(cd "$d" && sha256sum replica.cpp run.py build.sh source.sha256 static.sha256 prior.json) >"$out/drivers.sha256"
g=.deps/llama.cpp/ggml
lib=build/linux/llama
"${CXX:-g++}" -std=c++17 -march=x86-64-v3 -O3 -DNDEBUG -DGGML_USE_CPU -Wall -Wextra \
    -I"src/desktop" -I".deps/llama.cpp/include" -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu" \
    "$d/replica.cpp" -Wl,--wrap=llmcpu_dense_packed -Wl,--start-group \
    "$lib/src/libllama.a" "$lib/ggml/src/libggml-cpu.a" "$lib/ggml/src/libggml.a" \
    "$lib/ggml/src/libggml-base.a" -Wl,--end-group -pthread -ldl -lm -lcrypto -o "$out/replica"
nm -g --defined-only "$out/replica" | awk '$NF=="llmcpu_dense_packed"{a++}
    $NF=="__wrap_llmcpu_dense_packed"{b++} END{exit !(a==1 && b==1)}'
stat --format='%s bytes %n' "$out/replica"
(cd "$out" && sha256sum replica > binary.sha256)
mkdir "$out/guards"
check_guard() {
    local tag=$1 expect=$2
    shift 2
    taskset -c "${CHECK_CPU:-1}" env -i PATH="$PATH" "$@" "$out/replica" guard "$expect" \
        >"$out/guards/$tag.log" 2>&1 || { tail -12 "$out/guards/$tag.log";exit 1; }
    grep '^PASS head guard ' "$out/guards/$tag.log"
}
check_guard normal on LLMCPU_STOCK=0
for option in STOCK=1 VNNI=0 AVX512=0 AVX512=256 NO_PAIRS=1 NO_OFFSETS=1 NO_GROUPS=1 \
              NO_SGEMM=1 STREAM_ROWS=0 Q8_ONE_GRAIN=128; do
    check_guard "$option" off "LLMCPU_$option"
done
sha256sum -c "$d/source.sha256" "$d/static.sha256"
(cd "$d" && sha256sum -c -) <"$out/drivers.sha256"
(cd "$out" && sha256sum -c binary.sha256 && sha256sum guards/*.log > guards.sha256)
