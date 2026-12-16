#!/usr/bin/env bash
# Run from the project root with all probe sources beside this script.
set -euo pipefail
export LC_ALL=C
d=$(cd "$(dirname "$0")" && pwd)
w=$1
mkdir "$w"
w=$(cd "$w" && pwd)
sha256sum --quiet -c "$d/sources.sha256"
(cd "$d" && sha256sum build.sh run.sh dual.inc check.cpp bench.cpp sources.sha256 capture.py) >"$w/inputs.sha256"
# The uncalled conversion kernels in kquants.S reference GGML's global
# half table. Reserve its storage locally. All Q4_K paths here use F16C.
test "$(grep -Fxc '#include "q4rows_512.inc"' src/desktop/kquants_vl.S)" = 1
{
    sed '/^#include "q4rows_512\.inc"$/a #include "dual.inc"' src/desktop/kquants_vl.S
    printf '.comm ggml_table_f32_f16,262144,64\n'
} >"$w/variants.S"
cc -I src/desktop -I "$d" -c "$w/variants.S" -o "$w/variants.o"
flags=(-std=c++17 -march=x86-64-v3 -I src/desktop -Wall -Wextra -Werror)
c++ -O2 "${flags[@]}" "$d/check.cpp" "$w/variants.o" -o "$w/check"
"$w/check" >"$w/guard.log"
g++ -O3 "${flags[@]}" "$d/bench.cpp" "$w/variants.o" -o "$w/bench"
python3 -BS "$d/capture.py" --objects "$w"
"$w/bench" --check >"$w/check.log"
for compiler in cc c++ g++;do "$compiler" --version | sed -n '1p';done >"$w/tools"
sha256sum --quiet -c "$d/sources.sha256"
(cd "$d" && sha256sum --quiet -c "$w/inputs.sha256")
(cd "$w" && sha256sum variants.S variants.o check bench guard.log check.log tools inputs.sha256) >"$w/native.sha256"
cat "$w/guard.log" "$w/check.log"
