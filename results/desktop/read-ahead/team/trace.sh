#!/usr/bin/env bash
# Use from the repository root with a candidate source tree and fresh scratch path.
set -euo pipefail
export LC_ALL=C
test "$#" = 2 || { test "$#" = 3 && test "$3" = --sanitize; }
s=$1/src/desktop
w=$2
d=$(cd "$(dirname "$0")" && pwd)
g=.deps/llama.cpp/ggml/include
routes=results/desktop/read-ahead/down/routes.py
db=results/desktop/mxfp4-tickets/routes/database.json
mkdir "$w"
(cd "$d" && sha256sum trace.cpp trace.sh) >"$w/files.sha256"
sha256sum "$s/raw_team.hpp" "$s/raw_demand.hpp" "$routes" "$db" "$g"/{ggml.h,ggml-backend.h} >"$w/inputs.sha256"
python3 -BS "$routes" "$db" >"$w/counts"
test "$(wc -l <"$w/counts")" = 1560
flags=(-O2)
if [[ $# == 3 ]]; then flags=(-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all); fi
compiler=${CXX:-g++}
"$compiler" --version >"$w/compiler.log"
"$compiler" -std=c++17 "${flags[@]}" -Wall -Wextra -Werror -pthread -I"$s" -isystem "$g" "$d/trace.cpp" -o "$w/trace"
base=(timeout 90s env -i PATH="$PATH" LC_ALL=C LLMCPU_PREFETCH=gguf LLMCPU_RAW_DEMAND=1 LLMCPU_STOCK=0)
on=("${base[@]}" LLMCPU_RAW_TEAM=1)
(
    "${base[@]}" "$w/trace" off
    for mode in 0 01 10; do "${base[@]}" LLMCPU_RAW_TEAM="$mode" "$w/trace" off; done
    for opt in LLMCPU_RAW_DEMAND=0 LLMCPU_RAW_NEXT=1 LLMCPU_RAW_NEXT=observe LLMCPU_PREFETCH=other \
               LLMCPU_STOCK=1 LLMCPU_PACK_CREATE=1; do
        "${on[@]}" "$opt" "$w/trace" off
    done
    "${on[@]}" "$w/trace" on <"$w/counts"
    "${on[@]}" LLMCPU_RAW_NEXT=0 "$w/trace" on <"$w/counts"
) 2>&1 | tee "$w/result.log"
test "$(grep -c '^PASS disabled$' "$w/result.log")" = 10
test "$(grep -c '^PASS 1560 routes, 23 eligible, 276 cases,' "$w/result.log")" = 2
test "$(grep -c '^PASS dense and alternating selections,' "$w/result.log")" = 2
(cd "$d" && sha256sum -c --quiet -) <"$w/files.sha256"
sha256sum -c --quiet "$w/inputs.sha256"
(cd "$w" && sha256sum files.sha256 inputs.sha256 counts trace compiler.log result.log >outputs.sha256)
