#!/usr/bin/env bash
# Build from the repository root into a fresh directory.
set -euo pipefail
export LC_ALL=C
d=$(cd "$(dirname "$0")" && pwd)
w=$1
mkdir "$w"
w=$(cd "$w" && pwd)
sha256sum --quiet -c "$d/sources.sha256"
(cd "$d" && sha256sum build.sh run.sh generate.py check.cpp bench.cpp sources.sha256 capture.py) >"$w/inputs.sha256"
python3 -BS "$d/generate.py" --root . --out "$w/variants.S"
cc -I src/desktop -c "$w/variants.S" -o "$w/variants.o"
cc -I src/desktop -DPROBE_HINTS -c "$w/variants.S" -o "$w/faulting.o"
for mode in variants faulting;do
    target=check
    log=guard
    if [[ $mode == faulting ]];then target=faulting;log=faulting;fi
    c++ -std=c++17 -O2 -march=x86-64-v3 -I src/desktop "$d/check.cpp" "$w/$mode.o" -o "$w/$target"
    "$w/$target" >"$w/$log.log"
done
cmp "$w/guard.log" "$w/faulting.log"
g++ -std=c++17 -O3 -march=x86-64-v3 -I src/desktop -Wall -Wextra -Werror "$d/bench.cpp" "$w/variants.o" -o "$w/bench"
python3 -BS "$d/capture.py" --objects "$w"
"$w/bench" --check >"$w/check.log"
for compiler in cc c++ g++;do "$compiler" --version | sed -n '1p';done >"$w/tools"
sha256sum --quiet -c "$d/sources.sha256"
(cd "$d" && sha256sum --quiet -c "$w/inputs.sha256")
(cd "$w" && sha256sum variants.S variants.o faulting.o check faulting bench guard.log faulting.log check.log tools inputs.sha256) >"$w/native.sha256"
cat "$w/guard.log" "$w/check.log"
