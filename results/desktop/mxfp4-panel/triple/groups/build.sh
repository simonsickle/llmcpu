#!/usr/bin/env bash
# Run from the project root. Optional argument 2 is a separately checked
# desktop source tree with its own .deps and build/linux.
set -euo pipefail
export LC_ALL=C
d=$(cd "$(dirname "$0")" && pwd)
parent=$(cd results/desktop/mxfp4-panel/triple && pwd)
out=$1
if [[ $out != /* ]]; then out="$PWD/$out"; fi
tree="$out.src"
test ! -e "$out" && test ! -L "$out" && test ! -e "$tree" && test ! -L "$tree" || exit 2
mkdir -p "$tree"
# Share the original build and kernels. The guard checker resolves its
# own file path, so keep it beside the generated translation unit.
(cd "$parent" && sha256sum --quiet -c native/probe.sha256)
for f in build.sh sweep.sh triple.inc triple.hpp; do ln -s "$parent/$f" "$tree/$f"; done
cp "$parent/summarize.py" "$tree/"
python3 -BS - "$parent/probe.cpp" "$d/multi.cpp" "$tree/probe.cpp" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys
base,body,out=map(Path,sys.argv[1:])
raw=base.read_bytes()
if sha256(raw).hexdigest()!="41469a767f63565e74a824edcdca2a13e78c8c4a459b5f41d64c94ca7df3166e":
    raise ValueError("Expected published triple probe")
with out.open("xb") as file:
    file.write(raw[:raw.index(b"void time_cases(")]+body.read_bytes()+raw[raw.index(b"} // namespace"):])
PY
if (( $# == 2 )); then cd "$2"; fi
bash "$tree/build.sh" "$out"
python3 -BS "$tree/summarize.py" --native "$out"
