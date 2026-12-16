#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
w=$1
mkdir "$w"
sha256sum --quiet -c "$d/sources.sha256"
(cd "$d" && sha256sum build.sh run.sh generate.py check.cpp bench.cpp sources.sha256 capture.py) >"$w/inputs.sha256"
python3 -BS "$d/generate.py" --source . --out "$w/variants.S"
cc -I src/desktop -c "$w/variants.S" -o "$w/variants.o"
c++ -std=c++17 -O2 -I src/desktop "$d/check.cpp" "$w/variants.o" -o "$w/check"
g++ -std=c++17 -O3 -Wall -Wextra -Werror "$d/bench.cpp" "$w/variants.o" -o "$w/bench"
"$w/check" >"$w/guard.log"
# Unlike a prefetch hint, this access faults on a protected page.
sed -E 's/prefetcht[01] \[([^]]+)\]/cmp BYTE PTR [\1+63],0/' "$w/variants.S" >"$w/faulting.S"
test "$(grep -c 'cmp BYTE PTR .*+63\],0' "$w/faulting.S")" = 48
cc -I src/desktop -c "$w/faulting.S" -o "$w/faulting.o"
c++ -std=c++17 -O2 -I src/desktop "$d/check.cpp" "$w/faulting.o" -o "$w/faulting"
"$w/faulting" >"$w/faulting.log"
cmp "$w/guard.log" "$w/faulting.log"
"$w/bench" --check >"$w/check.log"
cat "$w/guard.log" "$w/check.log"
(cd "$w" && sha256sum variants.S variants.o check bench guard.log check.log) >"$w/native.sha256"
for compiler in cc c++ g++; do "$compiler" --version | sed -n '1p'; done >"$w/tools"
