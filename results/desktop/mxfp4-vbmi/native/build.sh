#!/usr/bin/env bash
# Recover the pinned llmcpu sources without modifying the current checkout.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo 'Usage: bash native/build.sh NEW_DIRECTORY' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git rev-parse --show-toplevel)
revision=567c6bc0affd2f3d119ff825d5f53a2afa337cdfc2daf71ee19b6ce4a003b54a
title='Split mapped Q4_0 prompt rows on AVX-512 and add opt-in two-stream Q4_K generation'
upstream=88405c1afe4557e6e90e078650d94d61a3a568aa
if ! git -C "$repo" cat-file -e "$revision^{commit}" 2>/dev/null; then
    # Some mirrors have a different object format. Check the actual file contents below.
    revision=$(git -C "$repo" log --all --fixed-strings --grep="$title" -1 --format=%H)
    [[ -n "$revision" && $(git -C "$repo" show -s --format=%s "$revision") == "$title" ]]
fi
mkdir "$1"
w=$(cd "$1" && pwd)
src=$w/source
mkdir "$src"
git -C "$repo" archive "$revision" -- src scripts tests Makefile | tar -x -C "$src"
python3 -BS "$here/verify.py" --base "$src"
git init -q "$src"
git -C "$src" apply --check "$here/../candidate.patch"
git -C "$src" apply "$here/../candidate.patch"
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
cmake -S "$src/src/desktop" -B "$w/candidate" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_UNITY_BUILD=OFF
cmake --build "$w/candidate" --target llama-server check-desktop-logits check-kquants --parallel 3
cmake -S "$src/src/desktop" -B "$w/reference" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLMCPU_REFERENCE_ONLY=ON
cmake --build "$w/reference" --target check-desktop-logits --parallel 3
(cd "$w" && sha256sum candidate/bin/{llama-server,check-desktop-logits,check-kquants} \
    reference/bin/check-desktop-logits > binaries.sha256)
