#!/usr/bin/env bash
# Instrument only the dispatch object. Link it before this candidate's CPU library.
set -euo pipefail
export TMPDIR=${TMPDIR:-/dev/shm}
repo=$1
stage=$2
out=$3
test ! -e "$out"
upstream=.deps/llama.cpp
g=$upstream/ggml
lib=$stage/llama
s=$repo/src/desktop
guard=results/desktop/granite-routing/pipeline/v3/guard.cpp
mkdir -p "$out/guards"
sha256sum "$guard" "$s"/{CMakeLists.txt,granite_pipe.inc,dispatch.cpp,rows.h,granite_rows.inc} \
  "$stage"/desktop-matmul.c "$lib/src/libllama.a" "$lib/ggml/src"/{libggml-cpu.a,libggml.a,libggml-base.a} >"$out/linked.sha256"
grep -q 'llmcpu_granite_pipe(cgraph, node_n, params)' "$stage/desktop-matmul.c"
cxx=${CXX:-g++}
"$cxx" -DGGML_AVX -DGGML_AVX2 -DGGML_BMI2 -DGGML_F16C -DGGML_FMA \
  -DGGML_SCHED_MAX_COPIES=4 -DGGML_SSE42 -DGGML_USE_CPU_REPACK -DGGML_USE_LLAMAFILE \
  -D_GNU_SOURCE -D_XOPEN_SOURCE=600 -I"$g" -I"$g/src" -I"$g/src/ggml-cpu" -I"$g/include" \
  -I"$s" -O3 -DNDEBUG -Wall -Wextra -Wno-unused-function -msse4.2 -mf16c -mfma -mbmi2 -mavx -mavx2 \
  -std=gnu++17 -DLLMCPU_TEST_GRANITE_PIPE "$s/dispatch.cpp" "$guard" \
  -Wl,--start-group "$lib/src/libllama.a" "$lib/ggml/src/libggml-cpu.a" \
  "$lib/ggml/src/libggml.a" "$lib/ggml/src/libggml-base.a" -Wl,--end-group -pthread -ldl -lm -o "$out/guard"
validate() {
    local tag=$1
    shift
    local opt=()
    if [[ "$tag" != normal ]];then opt=(off);fi
    env -i PATH="$PATH" LLMCPU_STOCK=0 LLMCPU_GRANITE_ROWS=1 LLMCPU_GRANITE_PIPE=1 \
        "$@" "$out/guard" "${opt[@]}" >"$out/guards/$tag.log" 2>&1 || {
        tail -10 "$out/guards/$tag.log";exit 1; }
    grep '^PASS Granite pipeline ' "$out/guards/$tag.log"
}
validate normal
for option in GRANITE_PIPE=0 GRANITE_PIPE=01 GRANITE_ROWS=0 STOCK=1 AVX512=0 AVX512=256 VNNI=0 \
    NO_PAIRS=1 DIRECT_Q4=1 DIRECT_RAW=1 RAW_Q4=0 PREFETCH=0 PREFETCH=1;do
    validate "$option" "LLMCPU_$option"
done
sha256sum -c "$out/linked.sha256"
(cd "$out" && sha256sum guard guards/*.log > evidence.sha256)
echo 'Granite hidden-state and fallback checks passed.'
