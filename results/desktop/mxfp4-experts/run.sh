#!/usr/bin/env bash
# Linux x86-64. Compile both synthetic programs against existing desktop archives.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "Usage: bash run.sh NEW_DIRECTORY" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
root=${LLMCPU_REPO:-"$here/../../.."}
root=$(cd "$root" && pwd)
ggml="$root/.deps/llama.cpp/ggml"
lib="$root/build/linux/llama/ggml/src"
test -s "$lib/libggml-cpu.a" || { echo "Build the Linux desktop CPU runtime first" >&2; exit 1; }
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
mkdir -p "$out/src/dual" "$out/raw"
cp "$here"/src/{candidate.hpp,bench.cpp,check.cpp,mapped8.S} "$out/src/"
cp "$here/src/dual/dual.S" "$out/src/dual/"

flags=(-std=c++17 -O3 -DNDEBUG -Wall -Wextra -march=x86-64-v3
    "-I$root/src/desktop" "-I$ggml/include" "-I$ggml/src" "-I$ggml/src/ggml-cpu")
libs=(-Wl,--start-group "$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a"
    -Wl,--end-group -ldl -lm -pthread)
compile() (
    cd "$out/src"
    if [[ "$1" == single ]]; then
        base=.
        gcc -c mapped8.S -o mapped8.o
        objects=(mapped8.o)
        sources=(mapped8.S)
    else
        cd dual
        base=..
        gcc -Doss47_mapped8=oss47_single -c ../mapped8.S -o single.o
        gcc -c dual.S -o dual.o
        objects=(single.o dual.o)
        sources=(dual.S ../mapped8.S)
    fi
    g++ "${flags[@]}" "$base/check.cpp" "${objects[@]}" "${libs[@]}" -o check
    g++ "${flags[@]}" "$base/bench.cpp" "${objects[@]}" \
        -Wl,--wrap=ggml_gemv_mxfp4_8x8_q8_0 -Wl,--wrap=llmcpu_pairs "${libs[@]}" -o bench
    sha256sum bench check "${sources[@]}" "$base"/{check.cpp,bench.cpp,candidate.hpp} > proof.sha256
)

trial() (
    local name=$1 rounds=$2 repetitions=$3
    local dir="$out/raw/$name"
    mkdir "$dir"
    cd "$out/src"
    if [[ "$name" != single ]]; then cd dual; fi
    sha256sum -c proof.sha256
    for option in LLMCPU_AVX512=512 LLMCPU_AVX512=256 LLMCPU_STOCK=1 LLMCPU_NO_MXFP4=1 LLMCPU_NO_PAIRS=1; do
        taskset -c 2 env -i PATH="$PATH" "$option" ./check | tee "$dir/$option.log"
        if [[ "$option" == LLMCPU_AVX512=512 ]]; then
            grep -q 'PASS enabled=1 .*E8M0=256' "$dir/$option.log"
        else
            grep -q 'PASS enabled=0 .*vector=0 E8M0=0' "$dir/$option.log"
        fi
    done
    for banks in 1 8; do
        taskset -c 0,2,4 env -i PATH="$PATH" LLMCPU_TRACE=1 ./bench "$banks" "$rounds" "$repetitions" \
            > "$dir/banks$banks.jsonl" 2> "$dir/banks$banks.log"
        grep -q 'llmcpu MXFP4 rows AVX-512 VNNI' "$dir/banks$banks.log"
        grep -q 'llmcpu MXFP4 GEMV AVX-512 VNNI' "$dir/banks$banks.log"
    done
)

compile single
compile dual
trial single 12 24
trial dual 12 24
trial confirm 24 48
python3 -BS "$here/verify.py" --rerun "$out" --tables | tee "$out/timings.md"
