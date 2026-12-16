#!/usr/bin/env bash
# Run from the root on Linux with a fresh scratch directory.
set -euo pipefail
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1
d=$(cd "$(dirname "$0")" && pwd)
w=$1
test ! -e "$w"
mkdir -p "$w"
r=results/desktop/mxfp4-tickets/routes/database.json
g=.deps/llama.cpp/ggml/include
(cd "$d" && sha256sum trace.sh trace.cpp routes.py prepare.py down_advice.hpp candidate.json candidate.patch) > "$w/files.sha256"
sha256sum "$r" "$g"/{ggml.h,ggml-backend.h} > "$w/inputs.sha256"
python3 -BS "$d/prepare.py" --headers "$w/headers"
python3 -BS "$d/routes.py" "$r" >"$w/counts"
test "$(wc -l < "$w/counts")" = 1560
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Werror -I"$w/headers" -isystem "$g" "$d/trace.cpp" -o "$w/trace"
run=(env -i PATH="$PATH" LC_ALL=C LLMCPU_PREFETCH=gguf LLMCPU_RAW_DEMAND=1 LLMCPU_STOCK=0)
(
    env -i PATH="$PATH" "$w/trace" off --guard
    "${run[@]}" "$w/trace" off --guard
    "${run[@]}" LLMCPU_RAW_DOWN=observe "$w/trace" observe --guard
    "${run[@]}" LLMCPU_RAW_DOWN=SPLIT "$w/trace" off --guard
    "${run[@]}" LLMCPU_RAW_DOWN=split LLMCPU_RAW_NEXT=observe "$w/trace" off --guard
    "${run[@]}" LLMCPU_RAW_DOWN=split LLMCPU_STOCK=1 "$w/trace" off --guard
    "${run[@]}" LLMCPU_RAW_DOWN=split LLMCPU_RAW_DEMAND=0 "$w/trace" off --guard
    "${run[@]}" LLMCPU_RAW_DOWN=split LLMCPU_MX_STRIP=64 "$w/trace" off --guard
    "${run[@]}" LLMCPU_RAW_DOWN=split LLMCPU_PREFETCH=other "$w/trace" off --guard
    "${run[@]}" LLMCPU_RAW_DOWN=split "$w/trace" split <"$w/counts"
) |tee "$w/result.log"
(cd "$d" && sha256sum -c --quiet -) <"$w/files.sha256"
sha256sum -c --quiet "$w/inputs.sha256"
(cd "$w" && sha256sum counts trace result.log headers/* >outputs.sha256)
