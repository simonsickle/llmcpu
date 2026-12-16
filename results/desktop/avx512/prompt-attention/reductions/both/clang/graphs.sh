#!/usr/bin/env bash
# Use from the repository root. Arguments: origin export, compiled Clang objects, fresh scratch
set -euo pipefail
u=$1
w=$2
work=$3
d=results/desktop/avx512/prompt-attention/reductions/both
mkdir "$work"
for flag in linux desktop-avx2;do
    src="$u/build/$flag"
    out="$work/$flag"
    lib=llama/ggml/src
    kind=wide
    if [[ "$flag" == desktop-avx2 ]];then kind=restricted;fi
    mkdir -p "$out/$lib"
    object="$out/desktop-ops.cpp.o"
    cp -p "$w/$flag.o" "$object"
    if nm -u -C "$object"|grep -F 'std::__1::';then echo 'Different C++ headers';exit 1;fi
    cp -p "$src/$lib"/libggml{,-base,-cpu}.a "$out/$lib/"
    ar rs "$out/$lib/libggml-cpu.a" "$object"
    ar p "$out/$lib/libggml-cpu.a" desktop-ops.cpp.o|cmp - "$object"
    sha256sum "$object" "$out/$lib"/libggml{,-base,-cpu}.a
    python3 -BuS "$d/graph.py" run "$out" "$src" "$work/guard-$flag" "$kind" --pack
    python3 -BS "$d/graph.py" audit --files "$work/guard-$flag/proof.json"
done
