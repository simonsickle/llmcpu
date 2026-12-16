#!/usr/bin/env bash
# Run in the Git checkout with all probe inputs beside this script.
set -euo pipefail
export LC_ALL=C
d=$(cd "$(dirname "$0")" && pwd)
w=$1
mkdir "$w"
w=$(cd "$w" && pwd)

# Rebuild the adjacent-row experiment's exact desktop code even if
# development has moved on. The checkout itself is never modified.
base=5ac4d89ba567576132498cd715f28df8bd71fbcc672a9775ea2f351d939189d1
git archive --format=tar "$base" src/desktop | tar -xf - -C "$w"
src=$w/src/desktop
(cd "$d" && sha256sum --quiet -c - <<'PINS'
45b09926422cd5ccd85ec11df9fdd3403a2dd764073713d5c874f9cb03da74f6  sources.sha256
03facdb6bc927f95ea020ae995a06eab775c021e466c0dd267607e54e2cf2043  dual.inc
PINS
)
(cd "$w" && sha256sum --quiet -c "$d/sources.sha256")
(cd "$d" && sha256sum build.sh run.sh dual.inc split.inc check.cpp bench.cpp sources.sha256 capture.py) >"$w/inputs.sha256"
# The uncalled conversion kernels in kquants.S reference GGML's global
# half table. Reserve its storage locally. All Q4_K paths here use F16C.
test "$(grep -Fxc '#include "q4rows_512.inc"' "$src/kquants_vl.S")" = 1
{
    sed '/^#include "q4rows_512\.inc"$/a #include "dual.inc"\n#include "split.inc"' "$src/kquants_vl.S"
    printf '.comm ggml_table_f32_f16,262144,64\n'
} >"$w/variants.S"
cc -I "$src" -I "$d" -c "$w/variants.S" -o "$w/variants.o"
cc -I "$src" -I "$d" -DLLMCPU_DUAL_TOUCH=1 -c "$w/variants.S" -o "$w/touch.o"
flags=(-std=c++17 -march=x86-64-v3 -I "$src" -Wall -Wextra -Werror)
c++ -O2 "${flags[@]}" "$d/check.cpp" "$w/variants.o" -o "$w/check"
c++ -O2 "${flags[@]}" "$d/check.cpp" "$w/touch.o" -o "$w/check-touch"
"$w/check" >"$w/guard.log"
"$w/check-touch" >"$w/touch-guard.log"
cmp "$w/guard.log" "$w/touch-guard.log"
g++ -O3 "${flags[@]}" "$d/bench.cpp" "$w/variants.o" -o "$w/bench"
g++ -O3 "${flags[@]}" "$d/bench.cpp" "$w/touch.o" -o "$w/bench-touch"
python3 -BS "$d/capture.py" --objects "$w"
"$w/bench" --check >"$w/check.log"
"$w/bench-touch" --check >"$w/touch.log"
cmp "$w/check.log" "$w/touch.log"
# Pin the original twelve reference digests and both short strips
# computed independently with the adjacent-row experiment.
(cd "$w" && printf '%s  check.log\n' \
    8d6ebb110390e7117764d16f72f5ed00b85c999d572dcae14713720160938d85 | sha256sum --quiet -c -)
for compiler in cc c++ g++;do "$compiler" --version | sed -n '1p';done >"$w/tools"
(cd "$w" && sha256sum --quiet -c "$d/sources.sha256")
(cd "$d" && sha256sum --quiet -c "$w/inputs.sha256")
(cd "$w" && sha256sum variants.S variants.o touch.o check check-touch bench bench-touch \
    guard.log touch-guard.log check.log touch.log tools inputs.sha256) >"$w/native.sha256"
cat "$w/guard.log" "$w/check.log"
