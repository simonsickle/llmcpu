#!/usr/bin/env bash
# One new output directory per sweep, on a single pinned logical CPU.
set -euo pipefail
export LC_ALL=C
d=$(cd "$(dirname "$0")" && pwd)
native=$1
out=$2
test ! -e "$out" && test ! -L "$out" || exit 2
mkdir -p "$out"
check() {
    (cd "$native" && sha256sum --quiet -c SHA256SUMS binary.sha256 guards.sha256)
    python3 -BS "$native.src/summarize.py" --native "$native"
}
check
cp "$native"/{binary,guards,probe}.sha256 "$out/"
cp "$native/SHA256SUMS" "$out/native.sha256"
seed=20200
for rows in 64 128; do
    for groups in 1 2 4 8; do
        for step in 1 4; do
            seed=$((seed+1))
            positions=$((16*groups))
            file="$out/2880-$rows-$positions-512-12-512-$step-$seed.jsonl"
            test ! -e "$file" || exit 2
            env -i PATH="$PATH" LLMCPU_STOCK=0 "$native/probe" time \
                2880 "$rows" "$positions" 512 12 512 "$step" "$seed" >"$file"
            tail -1 "$file"
        done
    done
done
check
(cd "$out" && sha256sum *.sha256 *.jsonl >SHA256SUMS)
python3 -BS "$d/summarize.py" "$out" --native "$native"
