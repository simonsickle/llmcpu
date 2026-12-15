#!/usr/bin/env bash
# Run the wrapped graph oracle, then build the synthetic traffic fixture.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo 'Usage: bash native.sh SOURCE_ROOT BUILD_ROOT NEW_DIRECTORY' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
source_root=$(cd "$1" && pwd)
build=$(cd "$2" && pwd)
python3 -BS "$here/verify.py" --candidate "$source_root"
mkdir "$3"
out=$(cd "$3" && pwd)
lib=$build/llama/ggml/src
ggml=$source_root/.deps/llama.cpp/ggml
flags=(-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wno-unused-function -march=x86-64-v3
       "-I$source_root/src/desktop" "-I$ggml/include" "-I$ggml/src" "-I$ggml/src/ggml-cpu")
libs=(-Wl,--start-group "$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a" -Wl,--end-group -ldl -lm -pthread)
wrap=(-Wl,--wrap=llmcpu_mx_panel_begin -Wl,--wrap=llmcpu_mx_panel_64 -Wl,--wrap=llmcpu_mxprepare512)
g++ "${flags[@]}" "$here/check.cpp" "${wrap[@]}" "${libs[@]}" -o "$out/check"
run=(taskset -c 0,2,4 env -i PATH="$PATH" LLMCPU_TRACE=1)
{
    "${run[@]}" LLMCPU_STOCK=0 LLMCPU_MX_PANEL=1 "$out/check" 1
    "${run[@]}" LLMCPU_STOCK=0 "$out/check" 0
    "${run[@]}" LLMCPU_STOCK=0 LLMCPU_MX_PANEL=0 "$out/check" 0
    "${run[@]}" LLMCPU_STOCK=1 LLMCPU_MX_PANEL=1 "$out/check" 0
    "${run[@]}" LLMCPU_STOCK=0 LLMCPU_MX_PANEL=1 LLMCPU_AVX512=0 "$out/check" 0
    "${run[@]}" LLMCPU_STOCK=0 LLMCPU_MX_PANEL=1 LLMCPU_AVX512=256 "$out/check" 0
    "${run[@]}" LLMCPU_STOCK=0 LLMCPU_MX_PANEL=1 LLMCPU_NO_MXFP4=1 "$out/check" 0
    "${run[@]}" LLMCPU_STOCK=0 LLMCPU_MX_PANEL=1 LLMCPU_NO_PAIRS=1 "$out/check" 0
    "${run[@]}" LLMCPU_STOCK=0 LLMCPU_MX_PANEL=1 LLMCPU_MX_STRIP=64 "$out/check" 0
} > "$out/native.txt" 2>&1
python3 -BS "$here/verify.py" --native "$out/native.txt"
g++ "${flags[@]}" "$here/flow.cpp" -Wl,--wrap=llmcpu_mx_panel_begin "${libs[@]}" -o "$out/flow"
(cd "$out" && sha256sum check flow > binaries.sha256)
