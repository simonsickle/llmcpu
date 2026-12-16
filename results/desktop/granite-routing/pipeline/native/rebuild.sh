#!/usr/bin/env bash
# Linux x86-64 with the b13171 checkout and GNU C++ toolchain already installed.
set -euo pipefail
test "$#" -eq 1 || { echo "Usage: bash rebuild.sh NEW_OUTPUT_DIRECTORY" >&2; exit 2; }
d=$(cd "$(dirname "$0")" && pwd -P)
root=$(pwd -P)
test -f results/desktop/granite-routing/pipeline/v3/guard.cpp
base=3a4a11cd474f3fb723c620f3e4cc9a83a9e005e1b51d1305e6af442ff9827474
test "$(git -C .deps/llama.cpp rev-parse HEAD)" = 88405c1afe4557e6e90e078650d94d61a3a568aa
test -z "$(git --no-optional-locks -C .deps/llama.cpp status --porcelain --untracked-files=no)"
test ! -e "$1" && test ! -L "$1" || { echo "Choose a fresh output directory" >&2; exit 2; }
python3 -BS "$d/verify.py" --history .
mkdir -- "$1"
work=$(cd "$1" && pwd -P)
repo=$work/source
stage=$work/build
mkdir "$repo"
git archive "$base" src scripts tests Makefile README.md DESKTOP.md llmcpu.ps1 | tar -xf - -C "$repo"
gzip -dc "$d/release.patch.gz" | patch --batch --fuzz=0 -p1 -d "$repo"
python3 -BS "$d/verify.py" --source "$repo"
export CC=gcc CXX=g++
cmake -S "$repo/src/desktop" -B "$stage" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA="$root/.deps/llama.cpp" -DLLMCPU_PROFILE=OFF \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF
cmake --build "$stage" --target llama-server check-desktop-logits check-kquants --parallel "${JOBS:-2}"
(cd "$stage" && sha256sum bin/llama-server bin/check-desktop-logits bin/check-kquants) >"$work/build.sha256"
env -i PATH="$PATH" "$stage/bin/check-kquants" >"$work/ungrouped.log" 2>&1
env -i PATH="$PATH" LLMCPU_STOCK=0 LLMCPU_GRANITE_ROWS=1 LLMCPU_GRANITE_PIPE=1 \
    LLMCPU_KV512=1 "$stage/bin/check-kquants" >"$work/kv512.log" 2>&1
TMPDIR="${TMPDIR:-/tmp}" bash "$d/guard.sh" "$repo" "$stage" "$work/observer" | tee "$work/guard.log"
python3 -BS "$d/verify.py" --fresh "$work"
