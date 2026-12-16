#!/usr/bin/env bash
# From the project root with the pinned Linux CPU runtime already built.
set -euo pipefail
export LC_ALL=C TMPDIR=${TMPDIR:-/dev/shm}
d=$(cd "$(dirname "$0")" && pwd)
k="$d"
if [[ ! -f "$k/triple.inc" ]]; then k="$d/../kernel"; fi
out=$1
test ! -e "$out" && test ! -L "$out" || exit 2
mkdir -p "$out/guards"
src=src/desktop
g=.deps/llama.cpp/ggml
lib=${MX_LIB:-build/linux/llama/ggml/src}
(cd "$lib" && sha256sum libggml-cpu.a libggml.a libggml-base.a) >"$out/static.sha256"
sha256sum "$src"/{kquants.S,kquants_vl.S,mxrows_512.hpp,rows.h,cpu.hpp,dispatch.cpp} \
    "$g/src/ggml-cpu/arch/x86/quants.c" "$g/src"/{ggml-common.h,ggml-impl.h} >"$out/source.sha256"
sha256sum "$src"/*.inc "$g/include"/{ggml,ggml-cpu,ggml-backend}.h >"$out/includes.sha256"
{
    (cd "$d" && sha256sum build.sh probe.cpp sweep.sh summarize.py)
    (cd "$k" && sha256sum triple.hpp triple.inc)
} >"$out/probe.sha256"
printf '#include "kquants_vl.S"\n#include "triple.inc"\n' >"$out/test.S"
gcc --version | sed -n '1p' >"$out/tools.txt"
g++ --version | sed -n '1p' >>"$out/tools.txt"
gcc -c -I"$src" -I"$k" "$out/test.S" -o "$out/test.o"
g++ -std=c++17 -march=x86-64-v3 -O3 -DNDEBUG -DGGML_USE_CPU -Wall -Wextra \
    -I"$src" -I"$k" -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu" "$d/probe.cpp" "$out/test.o" \
    -Wl,-z,noexecstack -Wl,--start-group "$lib"/{libggml-cpu.a,libggml.a,libggml-base.a} \
    -Wl,--end-group -pthread -ldl -lm -o "$out/probe"
nm -g --defined-only "$out/probe" | awk '$NF=="llmcpu_mxt_x8"{a++}
    $NF=="llmcpu_mxt_w3"{b++} $NF=="llmcpu_mxt_dot"{c++}
    $NF=="llmcpu_mxprepare512"{d++} $NF=="llmcpu_mxrows_8"{e++}
    END{exit !(a==1 && b==1 && c==1 && d==1 && e==1)}'
(cd "$out" && sha256sum probe test.S test.o >binary.sha256)
check() {
    local tag=$1 phase=$2
    shift 2
    env -i PATH="$PATH" "$@" "$out/probe" "$phase" >"$out/guards/$tag.log" 2>&1 || {
        cat "$out/guards/$tag.log";exit 1; }
    grep '^PASS mxtriple ' "$out/guards/$tag.log"
}
check normal guard LLMCPU_STOCK=0
check stock disabled LLMCPU_STOCK=1
for flag in AVX512=0 AVX512=256 VNNI=0 NO_MXFP4=1 NO_PAIRS=1; do
    check "$flag" disabled LLMCPU_STOCK=0 "LLMCPU_$flag"
done
sha256sum --quiet -c "$out/source.sha256" "$out/includes.sha256"
(cd "$lib" && sha256sum --quiet -c -) <"$out/static.sha256"
sed -n '1,4p' "$out/probe.sha256" | (cd "$d" && sha256sum --quiet -c -)
sed -n '5,6p' "$out/probe.sha256" | (cd "$k" && sha256sum --quiet -c -)
(cd "$out" && sha256sum --quiet -c binary.sha256 && sha256sum guards/*.log >guards.sha256 &&
    sha256sum *.sha256 tools.txt >SHA256SUMS)
cat "$out/binary.sha256"
echo "PASS mxtriple build and guards"
