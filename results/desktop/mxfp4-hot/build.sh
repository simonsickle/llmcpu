#!/usr/bin/env bash
# Export pinned sources to a new location, leaving the current checkout alone.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo 'Usage: bash build.sh NEW_DIRECTORY' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git rev-parse --show-toplevel)
revision=800ef181599e6076f84b055275e0b6ebe4d3acce5fd5228023848c9ae5fc96da
title='Enable ordered Qwen2.5 1.5B CPU queues and validate both weight layouts against single requests'
upstream=88405c1afe4557e6e90e078650d94d61a3a568aa
if ! git -C "$repo" cat-file -e "$revision^{commit}" 2>/dev/null; then
    # Mirrors with another object format can still verify the original file hashes.
    revision=$(git -C "$repo" log --all --fixed-strings --grep="$title" -1 --format=%H)
    [[ -n "$revision" && $(git -C "$repo" show -s --format=%s "$revision") == "$title" ]]
fi
mkdir "$1"
work=$(cd "$1" && pwd)
src=$work/source
mkdir "$src"
git -C "$repo" archive "$revision" -- src scripts tests Makefile | tar -x -C "$src"
python3 -BS "$here/verify.py" --base "$src"
git init -q "$src"
git -C "$src" apply --check "$here/candidate.patch"
git -C "$src" apply "$here/candidate.patch"
python3 -BS "$here/verify.py" --candidate "$src"
llama=$src/.deps/llama.cpp
mkdir "$src/.deps"
if git -C "$repo/.deps/llama.cpp" cat-file -e "$upstream^{commit}" 2>/dev/null; then
    git clone -q --no-checkout "$repo/.deps/llama.cpp" "$llama"
else
    git init -q --object-format=sha1 "$llama"
    git -C "$llama" fetch --depth 1 https://github.com/ggml-org/llama.cpp.git "$upstream"
fi
git -C "$llama" checkout -q --detach "$upstream"
test "$(git -C "$llama" rev-parse HEAD)" = "$upstream"
cmake -S "$src/src/desktop" -B "$work/candidate" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/candidate" --target llama-server check-desktop-logits check-kquants --parallel 3
cmake -S "$src/src/desktop" -B "$work/reference" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLMCPU_REFERENCE_ONLY=ON
cmake --build "$work/reference" --target check-desktop-logits --parallel 3
bin=$work/candidate/bin
"$bin/check-kquants"
env LLMCPU_STOCK=0 LLMCPU_MX_CACHE=2 LLMCPU_MX_CACHE_MIN=4 LLMCPU_TRACE=1 "$bin/check-kquants"
env LLMCPU_STOCK=0 LLMCPU_MX_CACHE=2 LLMCPU_MX_CACHE_MIN=4 LLMCPU_AVX512=0 LLMCPU_VNNI=0 "$bin/check-kquants"
bash "$here/native.sh" "$src" "$work/candidate" "$work/native"
