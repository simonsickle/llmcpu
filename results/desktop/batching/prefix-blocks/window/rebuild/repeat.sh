#!/usr/bin/env bash
# Use the checkout of the two-file window update and fresh build outputs.
set -euo pipefail
if [[ "$#" != 2 ]]; then
    echo "Pass a patched client checkout and a new output directory." >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$1" && pwd)
out=$2
wide="$repo/build/linux/bin/llama-server"
narrow="$repo/build/desktop-avx2/bin/llama-server"
test -x "$wide" && test -x "$narrow"
mkdir "$out"
sha256sum "$wide" "$narrow" >"$out/servers.sha256"
read -r wide_hash _ <"$out/servers.sha256"
read -r narrow_hash _ < <(tail -n 1 "$out/servers.sha256")
test "$wide_hash" != "$narrow_hash"
reports=()
for isa in avx512 avx2; do
    flags=(--binary "$wide" --binary-sha "$wide_hash")
    if [[ $isa == avx2 ]]; then
        flags=(--binary "$narrow" --binary-sha "$narrow_hash" --avx2)
    fi
    for model in qwen3-0.6b granite-moe; do
        label=q3
        if [[ $model == granite-moe ]]; then label=granite; fi
        stem="$out/window62-$isa-$label"
        taskset -c 0,2,4 python3 -BuS "$here/run.py" "$model" --repo "$repo" --steps 8 \
            "${flags[@]}" --out "$stem.json" 2>&1 | tee "$stem.log"
        reports+=("$stem.json")
    done
done
sha256sum -c "$out/servers.sha256"
python3 -BS "$here/check.py" --complete --operator "$repo" --avx512-sha "$wide_hash" \
    --avx2-sha "$narrow_hash" "${reports[@]}"
