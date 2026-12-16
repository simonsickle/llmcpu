#!/usr/bin/env bash
# Reuse the upstream graph libraries and build both arithmetic probes with Clang.
set -euo pipefail
export LC_ALL=C
s=$1
b=$2
out=$3
mkdir "$out"
d=results/desktop/avx512/prompt-attention/reductions
g=.deps/llama.cpp/ggml
lib="$b/llama/ggml/src"
archives=("$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a")
z=$(python3 -B -c 'from pathlib import Path; import ziglang; print(Path(ziglang.__file__).parent)')
"$z/zig" cc --version
for test in max softmax; do
    file=maximum.cpp
    if [[ $test == softmax ]]; then file=probe.cpp;fi
    where=$out/$test
    mkdir "$where"
    sha256sum "$d/$test/$file" "$s"/src/desktop/{CMakeLists.txt,fa512.inc,fa512_math.inc,fa512_external.h,fa512_max.inc,fa512_softmax.inc} \
        "$g/src/ggml-impl.h" "$g/src/ggml-cpu/vec.cpp" "$g/src/ggml-cpu/vec.h" "$g/src/ggml-cpu/ops.cpp" "${archives[@]}" >"$where/inputs.sha256"
    "$z/zig" cc -target x86_64-linux-gnu -mcpu=x86_64_v3 -O3 -DNDEBUG -std=c++17 \
        -DGGML_USE_CPU -DGGML_SCHED_MAX_COPIES=4 -I"$s/src/desktop" -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu" \
        -nostdinc -nostdinc++ -isystem /usr/include/c++/14 -isystem /usr/include/x86_64-linux-gnu/c++/14 \
        -isystem "$z/lib/include" -isystem /usr/include/x86_64-linux-gnu -isystem /usr/include \
        -c "$d/$test/$file" -o "$where/probe.o"
    g++ "$where/probe.o" -Wl,-z,noexecstack -Wl,--start-group "${archives[@]}" -Wl,--end-group -pthread -ldl -lm -o "$where/probe"
    sha256sum "$where/probe.o" "$where/probe" >>"$where/inputs.sha256"
    env -i PATH="$PATH" LC_ALL=C LLMCPU_STOCK=0 LLMCPU_TRACE=1 LLMCPU_FA512=1 "LLMCPU_FA512_${test^^}=1" \
        "$where/probe" >"$where/run.log" 2>&1 || { cat "$where/run.log"; exit 1; }
    cat "$where/run.log"
    test "$(grep -Fxc "llmcpu tiled attention $test AVX-512" "$where/run.log")" = 1
    test "$(grep -c '^PASS ' "$where/run.log")" = 3
    sha256sum -c --quiet "$where/inputs.sha256"
    (cd "$where" && sha256sum inputs.sha256 run.log >receipts.sha256)
done
