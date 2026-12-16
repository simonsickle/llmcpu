#!/usr/bin/env bash
# Use the server and checker from the sibling native rebuild.
set -euo pipefail
[[ $# == 2 ]] || { echo 'Use reproduce.sh NATIVE_BUILD NEW_DIRECTORY_UNDER_LOCAL_RUNS' >&2; exit 2; }
root=$(pwd -P)
d=$(cd "$(dirname "$0")" && pwd -P)
native="$d/../native"
work=$(cd "$1" && pwd -P)
dest=$(realpath -m "$2")
[[ "$dest" == "$root"/local-runs/* && ! -e "$dest" && ! -L "$dest" ]]
repo="$work/source"
bin="$work/build/bin"
test -f "$root/build/upstream/bin/check-desktop-logits"
test -d "$root/models"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
python3 -BS "$native/verify.py" --fresh "$work"
python3 -BS "$d/audit.py" --extract "$dest"
if ! test -e "$repo/models"; then ln -s "$root/models" "$repo/models"; fi
cd "$dest"
mkdir -p local-runs/index-check build
ln -s "$repo" local-runs/index-check/pipe73
src=local-runs/slot74
# The link driver expects a mutable stage in the original private workspace.
# Substitute only the source and Ninja directories for the new build.
python3 -BS - "$work" <<'PY'
from pathlib import Path
import sys
work = Path(sys.argv[1])
folder = Path("local-runs/slot74")
text = (folder / "link.py").read_text()
for old, new in [("stage=root/'local-runs/index-check/raw17'", "stage=Path(" + repr(str(work/"source")) + ")"),
                 ("b=stage/'build/stage'", "b=Path(" + repr(str(work/"build")) + ")")]:
    if text.count(old) != 1:
        raise ValueError("Different private linker paths")
    text = text.replace(old, new)
with (folder / "link-run.py").open("x") as f:
    f.write(text)
PY
python3 -BuS "$src/link-run.py" build/pipe74-probe > "$src/link.log" 2>&1
gzip -dc "$d/probe/granite_pipe.inc.gz" | cmp - build/pipe74-probe/granite_pipe.inc
sha=$(sha256sum "$bin/llama-server" | cut -d' ' -f1)
ch=$(sha256sum "$bin/check-desktop-logits" | cut -d' ' -f1)
for n in 2 4; do
    cpus=0,2
    if [[ "$n" == 4 ]]; then cpus=0,1,2,4; fi
    run=(taskset -c "$cpus" python3 -BuS)
    "${run[@]}" "$src/observe.py" proof --workers "$n" --repo "$repo" \
        --binary "$bin/llama-server" --server-sha "$sha" \
        --checker "$bin/check-desktop-logits" --checker-sha "$ch" \
        --out "$src/observed-$n.json" 2>&1 | tee "$src/explain$n.log"
    "${run[@]}" "$src/diagnose.py" "$n" 2>&1 | tee "$src/reasons$n.log"
done
python3 -BS "$d/audit.py" --fresh "$dest"
