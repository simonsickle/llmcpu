#!/usr/bin/env bash
# From the repository root, after a normal Linux desktop build.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
out=$1
test ! -e "$out" && test ! -L "$out" || exit 2
mkdir -p "$out"/guards
export TMPDIR=${TMPDIR:-/dev/shm} LC_ALL=C
src=src/desktop
g=.deps/llama.cpp/ggml
lib=${MX_LIB:-build/linux/llama/ggml/src}
archives=("$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a")
sha256sum "$src"/{kquants.S,kquants_vl.S,mxrows_512.inc,mxrows_512.hpp,rows.h,cpu.hpp,dispatch.cpp} \
    "$g/src/ggml-cpu/arch/x86/quants.c" >"$out/source.sha256"
sha256sum "$src"/*.inc "$g/include"/{ggml,ggml-cpu,ggml-backend}.h > "$out/includes.sha256"
sha256sum "${archives[@]}" >"$out/static.sha256"
(cd "$d" && sha256sum build.sh compact.inc compact.hpp probe.cpp sweep.sh summarize.py) >"$out/probe.sha256"

# The stock kernels and all ABI macros come from the real source.
# Only insert the candidate while both original macros are available.
test "$(grep -c '^\.purgem mxrows_weights$' "$src/mxrows_512.inc")" = 1
cp "$src/kquants_vl.S" "$out/"
sed '/^\.purgem mxrows_weights$/i #include "compact.inc"' "$src/mxrows_512.inc" >"$out/mxrows_512.inc"
grep -Fx '#include "compact.inc"' "$out/mxrows_512.inc"
"${CC:-gcc}" -c -I"$src" -I"$d" "$out/kquants_vl.S" -o "$out/test.o"
"${CXX:-g++}" -std=c++17 -march=x86-64-v3 -O3 -DNDEBUG -DGGML_USE_CPU -Wall -Wextra \
    -I"$src" -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu" "$d/probe.cpp" "$out/test.o" \
    -Wl,-z,noexecstack -Wl,--start-group "${archives[@]}" -Wl,--end-group \
    -pthread -ldl -lm -o "$out/probe"
nm -g --defined-only "$out/probe" | awk '$NF=="llmcpu_mxc_prepare"{a++}
    $NF=="llmcpu_mxprepare512"{b++} $NF~/^llmcpu_mxc_[5-8]$/{c++}
    $NF~/^llmcpu_mxrows_[5-8]$/{d++} END{exit !(a==1 && b==1 && c==4 && d==4)}'
objects=(test.o)
if [[ "${COFF:-0}" = 1 ]];then
    "${ZIG_PYTHON:-.venv/bin/python}" -m ziglang cc -target x86_64-windows-msvc -I"$src" -I"$d" \
        -c "$out/kquants_vl.S" -o "$out/test.obj"
    objects+=(test.obj)
fi
(cd "$out" && sha256sum probe kquants_vl.S mxrows_512.inc "${objects[@]}" >binary.sha256)
check() {
    local tag=$1 phase=$2
    shift 2
    env -i PATH="$PATH" "$@" "$out/probe" "$phase" >"$out/guards/$tag.log" 2>&1 || {
        cat "$out/guards/$tag.log";exit 1; }
    grep '^PASS mxcompact ' "$out/guards/$tag.log"
}
check normal guard LLMCPU_STOCK=0
check stock disabled LLMCPU_STOCK=1
for flag in AVX512=0 AVX512=256 VNNI=0 NO_MXFP4=1 NO_PAIRS=1;do
    check "$flag" disabled LLMCPU_STOCK=0 "LLMCPU_$flag"
done
sha256sum -c --quiet "$out/source.sha256" "$out/includes.sha256" "$out/static.sha256"
(cd "$d" && sha256sum -c --quiet -) <"$out/probe.sha256"
(cd "$out" && sha256sum -c --quiet binary.sha256 && sha256sum guards/*.log >guards.sha256)
cat "$out/binary.sha256"
echo "PASS mxcompact build and guards"
