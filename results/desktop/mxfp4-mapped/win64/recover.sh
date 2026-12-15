#!/usr/bin/env bash
# Recover only the pre-experiment desktop sources into a fresh directory.
set -euo pipefail
if [[ $# -ne 1 ]]; then
    echo "Usage: bash recover.sh NEW_DIRECTORY" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git rev-parse --show-toplevel)
revision=800ef181599e6076f84b055275e0b6ebe4d3acce5fd5228023848c9ae5fc96da
title='Enable ordered Qwen2.5 1.5B CPU queues and validate both weight layouts against single requests'
upstream=88405c1afe4557e6e90e078650d94d61a3a568aa
if ! git -C "$repo" cat-file -e "$revision^{commit}" 2>/dev/null; then
    # Mirrors may use a different Git object format. Validate the files too.
    revision=$(git -C "$repo" log --all --fixed-strings --grep="$title" -1 --format=%H)
    [[ -n "$revision" && $(git -C "$repo" show -s --format=%s "$revision") == "$title" ]]
fi
mkdir "$1"
dest=$(cd "$1" && pwd)
git -C "$repo" archive "$revision" -- src scripts tests Makefile | tar -x -C "$dest"
python3 -BS "$here/verify.py" --base "$dest"
llama=$dest/.deps/llama.cpp
mkdir -p "$dest/.deps"
if git -C "$repo/.deps/llama.cpp" cat-file -e "$upstream^{commit}" 2>/dev/null; then
    git clone -q --no-checkout "$repo/.deps/llama.cpp" "$llama"
else
    git init -q --object-format=sha1 "$llama"
    git -C "$llama" fetch --depth 1 https://github.com/ggml-org/llama.cpp.git "$upstream"
fi
git -C "$llama" checkout -q --detach "$upstream"
test "$(git -C "$llama" rev-parse HEAD)" = "$upstream"
cmake -S "$dest/src/desktop" -B "$dest/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$dest/build/linux" --target ggml-cpu ggml ggml-base --parallel 3
