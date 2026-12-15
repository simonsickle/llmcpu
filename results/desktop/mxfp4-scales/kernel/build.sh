#!/usr/bin/env bash
# Linux x86-64, from the repository root.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
out=$1
test ! -e "$out"
export TMPDIR=${TMPDIR:-/dev/shm}
sha256sum -c "$d/static.sha256" "$d/source.sha256"
mkdir -p "$out"
(cd "$d" && sha256sum window.S window.hpp wrap.cpp probe.cpp source.sha256 static.sha256 build.sh) >"$out/sources.sha256"
g=.deps/llama.cpp/ggml
lib=build/linux/llama
"${CXX:-g++}" -std=c++17 -march=x86-64-v3 -O3 -DNDEBUG -DGGML_USE_CPU -Wall -Wextra \
    -I"src/desktop" -I".deps/llama.cpp/include" -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu" \
    "$d/window.S" "$d/wrap.cpp" "$d/probe.cpp" \
    -Wl,--wrap=llmcpu_mxprepare512 -Wl,--wrap=llmcpu_mxrows_1 -Wl,--start-group \
    "$lib/src/libllama.a" "$lib/ggml/src/libggml-cpu.a" "$lib/ggml/src/libggml.a" \
    "$lib/ggml/src/libggml-base.a" -Wl,--end-group -pthread -ldl -lm -o "$out/probe"
nm -g --defined-only "$out/probe" | awk '$NF=="llmcpu_mxprepare512"{a++}
    $NF=="__wrap_llmcpu_mxprepare512"{b++} $NF=="llmcpu_mxrows_1"{c++}
    $NF=="__wrap_llmcpu_mxrows_1"{d++} $NF=="mxscale65_try"{e++}
    END{exit !(a==1 && b==1 && c==1 && d==1 && e==1)}'
stat --format='%s bytes %n' "$out/probe"
(cd "$out" && sha256sum probe > binary.sha256)
mkdir "$out/guards"
check() {
    local tag=$1 phase=$2
    shift 2
    taskset -c "${CHECK_CPU:-1}" env -i PATH="$PATH" "$@" "$out/probe" "$phase" \
        >"$out/guards/$tag.log" 2>&1 || { tail -15 "$out/guards/$tag.log"; exit 1; }
    grep '^PASS mxscale65 ' "$out/guards/$tag.log"
}
check normal guard LLMCPU_STOCK=0
check absent disabled
check stock disabled LLMCPU_STOCK=1
for setting in VNNI=0 AVX512=0 AVX512=256 NO_PAIRS=1 NO_MXFP4=1; do
    check "$setting" disabled LLMCPU_STOCK=0 "LLMCPU_$setting"
done
sha256sum -c "$d/static.sha256" "$d/source.sha256"
(cd "$d" && sha256sum -c -) <"$out/sources.sha256"
(cd "$out" && sha256sum -c binary.sha256 && sha256sum guards/*.log > guards.sha256)
