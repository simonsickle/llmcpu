#!/usr/bin/env bash
# Run at repository root after the unmodified 522acd6 release was built.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
out=$1
test ! -e "$out"
export TMPDIR=${TMPDIR:-/dev/shm}
sha256sum -c "$d/static.sha256" "$d/source.sha256"
mkdir -p "$out/guards"
(cd "$d" && sha256sum granite_pipe.inc prepare.py guard.cpp build.sh candidate.patch source.sha256 static.sha256) > "$out/driver.sha256"
python3 -BS "$d/prepare.py" --out "$out"
sha256sum build/linux/desktop-matmul.c "$out/desktop-matmul.c" "$out/dispatch.cpp" > "$out/units.sha256"
l=.deps/llama.cpp
g=$l/ggml
lib=build/linux/llama
cxx=${CXX:-g++}
common=(-DGGML_AVX -DGGML_AVX2 -DGGML_BMI2 -DGGML_F16C -DGGML_FMA
    -DGGML_SCHED_MAX_COPIES=4 -DGGML_SSE42 -DGGML_USE_CPU_REPACK -DGGML_USE_LLAMAFILE
    -D_GNU_SOURCE -D_XOPEN_SOURCE=600 -I"$g" -I"$g/src" -I"$g/src/ggml-cpu" -I"$g/include"
    -I"$d" -I"src/desktop" -O3 -DNDEBUG -Wall -Wextra -Wno-unused-function
    -msse4.2 -mf16c -mfma -mbmi2 -mavx -mavx2)
archives=(-Wl,--start-group "$lib/src/libllama.a" "$lib/ggml/src/libggml-cpu.a"
    "$lib/ggml/src/libggml.a" "$lib/ggml/src/libggml-base.a" -Wl,--end-group -pthread -ldl -lm)
"${CC:-gcc}" "${common[@]}" -std=gnu11 -Werror=implicit-function-declaration \
    -c "$out/desktop-matmul.c" -o "$out/matmul.o"
"$cxx" "${common[@]}" -std=gnu++17 -DLLMCPU_TEST_GRANITE_PIPE \
    "$out/dispatch.cpp" "$d/guard.cpp" "$out/matmul.o" "${archives[@]}" -o "$out/guard"
validate() {
    local tag=$1
    shift
    local opt=()
    if [[ $tag != normal ]]; then opt=(off); fi
    taskset -c "${CHECK_CPUS:-1}" env -i PATH="$PATH" LLMCPU_STOCK=0 \
        LLMCPU_GRANITE_ROWS=1 LLMCPU_GRANITE_PIPE=1 "$@" "$out/guard" "${opt[@]}" \
        > "$out/guards/$tag.log" 2>&1 || { tail -15 "$out/guards/$tag.log"; exit 1; }
    grep '^PASS Granite pipeline ' "$out/guards/$tag.log"
}
validate normal
for option in GRANITE_PIPE=0 GRANITE_PIPE=01 GRANITE_ROWS=0 STOCK=1 AVX512=0 AVX512=256 VNNI=0 \
              NO_PAIRS=1 DIRECT_Q4=1 DIRECT_RAW=1;do
    validate "$option" "LLMCPU_$option"
done
# The ordinary object omits the hidden-state observer entirely.
"$cxx" "${common[@]}" -std=gnu++17 -c "$out/dispatch.cpp" -o "$out/dispatch.o"
nm -g "$out/dispatch.o" | awk '$NF=="llmcpu_granite_pipe"{a++}
    $NF=="llmcpu_test_granite_hidden"{b++} END{exit !(a==1 && b==0)}'
if [[ ${CHECKER:-1} == 1 ]]; then
    "$cxx" -std=c++17 -DGGML_USE_CPU -I"$l/src" -I"$l/include" -I"$g/include" -O3 -DNDEBUG \
        tests/desktop_logits.cpp "$out/matmul.o" "$out/dispatch.o" "${archives[@]}" \
        -o "$out/check-desktop-logits"
    (cd "$out" && sha256sum check-desktop-logits >checker.sha256)
fi
sha256sum -c "$d/static.sha256" "$d/source.sha256" "$out/units.sha256"
(cd "$d" && sha256sum -c -) < "$out/driver.sha256"
(cd "$out" && sha256sum guard guards/*.log matmul.o dispatch.o > evidence.sha256)
