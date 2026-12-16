#!/usr/bin/env bash
# Recover the exact source of the integrated Linux build, optionally build it.
set -euo pipefail
root=$PWD
d=$(cd "$(dirname "$0")" && pwd)
work=$(realpath -m "$1")
src="$work/src"
mkdir "$work"
mkdir "$src"
base=7e42badc378ba05b8f6945462c9076e14f4addf551d8827c96bdf1873d0e98cd
git archive "$base" src scripts tests Makefile README.md DESKTOP.md llmcpu.ps1 | tar -x -C "$src"
for file in batching/rebuild89/source/release.patch.gz kv-wide/hint/release.patch.gz avx512/fallback/restricted/restricted.patch.gz; do
    gzip -dc "results/desktop/$file" | patch -d "$src" -p1 --batch --forward -s -F0
done
(cd "$src" && sha256sum -c --quiet "$d/release.sha256")
python3 -BS "$d/verify.py" --source-only "$src"
echo "Prepared $src"
if [[ ${2:-} == --build ]]; then
    ln -s "$root/.deps" "$src/.deps"
    ln -s "$root/results" "$src/results"
    (cd "$src" && JOBS=${JOBS:-1} bash scripts/build_desktop.sh --offline)
    bash results/desktop/kv-wide/hint/guard.sh "$src" "$src/build/linux" "$work/guard" wide
    (cd "$src/build/linux" && sha256sum bin/{check-kquants,check-desktop-logits,llama-server,llama-bench,pack-palette,fit-screen}) >"$work/binaries.sha256"
    cp "$d"/{tree,release.sha256} "$work"
fi
