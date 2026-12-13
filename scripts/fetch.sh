#!/bin/bash
# Public checkpoints. Usage: scripts/fetch.sh [stories15M|stories110M|tinyllama|all]
set -euo pipefail
mkdir -p models
fetch() {
    local dest="models/$1" hash="$2" url="$3"
    if [[ ! -e "$dest" ]]; then
        curl --fail --location --retry 3 "$url" -o "$dest.part"
        printf '%s  %s\n' "$hash" "$dest.part" | sha256sum -c -
        mv "$dest.part" "$dest"
    else
        printf '%s  %s\n' "$hash" "$dest" | sha256sum -c -
    fi
}
target=${1:-stories15M}
case "$target" in
    stories15M|stories110M|tinyllama|all) ;;
    *) echo "Unknown model $target" >&2; exit 1;;
esac
base=https://huggingface.co/karpathy/tinyllamas/resolve/main
fetch tokenizer.bin 50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361 \
    https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin
if [[ $target == stories15M || $target == all ]]; then
    fetch stories15M.bin cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a "$base/stories15M.bin"
fi
if [[ $target == stories110M || $target == all ]]; then
    fetch stories110M.bin 515267168726a1ed1317a64a408492e6af3b67c1f71c5bd98c01d9d721803a24 "$base/stories110M.bin"
fi
if [[ $target == tinyllama || $target == all ]]; then
    if [[ ! -e models/tinyllama.bin ]]; then
        fetch tiny.safetensors 6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933 \
        https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/resolve/main/model.safetensors
        python3 scripts/tinyllama.py models/tiny.safetensors models/tinyllama.bin.part
        mv models/tinyllama.bin.part models/tinyllama.bin
    fi
    echo '0a89116dd12a5c907d852a1f3d1499bbc9ae186826314a7f98334b8dbda20056  models/tinyllama.bin' | sha256sum -c -
fi
