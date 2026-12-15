#!/usr/bin/env bash
# Produce a separate width-two checker through the identical static link recipe.
set -euo pipefail
exec python3 -BS - "$0" "$@" <<'PY'
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory

source = Path(sys.argv[1]).resolve().parent
if len(sys.argv) not in (3,4):
    sys.exit("usage: build-pairs.sh NEW-EXECUTABLE [BUILD-DIR]")
# The event stream still contains all 32 multiplicities. Admit two token rows
# in addition to the prompt and its final cropped layer. Python checks every
# event's exact expected width and counts for this run.
cpp = (source/"routes.cpp").read_text()
before = "(x->ne[2] != 1 && x->ne[2] != 32)"
after = "(x->ne[2] != 1 && x->ne[2] != 2 && x->ne[2] != 32)"
if cpp.count(before)!=1:
    sys.exit("unexpected original observer")
with TemporaryDirectory(dir=Path(sys.argv[2]).resolve().parent) as tmp:
    stage = Path(tmp)
    (stage/"build.sh").write_bytes((source/"build.sh").read_bytes())
    (stage/"routes.cpp").write_text(cpp.replace(before,after))
    run(["bash",stage/"build.sh",*sys.argv[2:]],check=True)
PY
