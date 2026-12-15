#!/usr/bin/env bash
# From a standard Linux CPU build. Use a fresh output directory.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
base=$1
out=$2
test ! -e "$out"
mkdir -p "$out"
lib=$PWD/build/linux/llama/ggml/src
ggml=$PWD/.deps/llama.cpp/ggml
python3 -BS "$d/derive.py" "$base" "$out/widths.cpp"
sha256sum "$d/derive.py" "$d/build.sh" "$base" "$out/widths.cpp" "$lib"/libggml{,-cpu,-base}.a >"$out/inputs.sha256"
opt=(-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wno-unused-function -march=x86-64-v3
     -Isrc/desktop -I"$ggml/include" -I"$ggml/src" -I"$ggml/src/ggml-cpu")
link=(-Wl,--wrap=llmcpu_mx_strip -Wl,--start-group "$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a"
      -Wl,--end-group -pthread -ldl -lm)
g++ "${opt[@]}" -DCOUNT_PANELS "$out/widths.cpp" -Wl,--wrap=llmcpu_mxprepare512 "${link[@]}" -o "$out/probe"
g++ "${opt[@]}" "$out/widths.cpp" "${link[@]}" -o "$out/sweep"
sha256sum -c "$out/inputs.sha256"
sha256sum "$out/probe" "$out/sweep" >"$out/outputs.sha256"
for path in "$out/probe" "$out/sweep"; do
    nm -g --defined-only "$path" >"$path.txt"
    grep -q ' T __wrap_llmcpu_mx_strip$' "$path.txt"
    if [[ "$path" == */probe ]]; then
        grep -q ' T __wrap_llmcpu_mxprepare512$' "$path.txt"
    elif grep -q ' T __wrap_llmcpu_mxprepare512$' "$path.txt"; then
        exit 1
    fi
done
sha256sum -c "$out/outputs.sha256"
