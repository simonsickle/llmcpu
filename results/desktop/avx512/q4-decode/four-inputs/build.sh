#!/usr/bin/env bash
# From a checkout that contains the original desktop revision, build in a fresh directory.
set -euo pipefail
export LC_ALL=C
d=$(cd "$(dirname "$0")" && pwd)
mkdir "$1"
w=$(cd "$1" && pwd)

base=5495e178bde42581a17be317cfd67ec0d4bde4045a52ea196d05ea5297a5dd41
git archive --format=tar "$base" src/desktop | tar -xf - -C "$w"
src=$w/src/desktop
(cd "$d" && printf '%s  sources.sha256\n' \
    93d36624335a02c90ddbd2638cfb369c63cb74e1dafb67c028876a6cb36fa4f1 | sha256sum --quiet -c -)
(cd "$w" && sha256sum --quiet -c "$d/sources.sha256")
(cd "$d" && sha256sum build.sh run.sh quad.inc word.inc check.cpp bench.cpp sources.sha256 capture.py) >"$w/inputs.sha256"

# Keep the desktop assembly intact except for the two additional kernels.
# Uncalled conversion routines require space for GGML's half table.
test "$(grep -Fxc '#include "q4rows_512.inc"' "$src/kquants_vl.S")" = 1
{
    sed '/^#include "q4rows_512\.inc"$/a #include "quad.inc"\n#include "word.inc"' "$src/kquants_vl.S"
    printf '.comm ggml_table_f32_f16,262144,64\n'
} >"$w/variants.S"
cc -I "$src" -I "$d" -c "$w/variants.S" -o "$w/variants.o"
flags=(-std=c++17 -march=x86-64-v3 -I "$src" -Wall -Wextra -Werror)
c++ -O2 "${flags[@]}" "$d/check.cpp" "$w/variants.o" -o "$w/check"
g++ -O3 "${flags[@]}" "$d/bench.cpp" "$w/variants.o" -o "$w/bench"
python3 -BS "$d/capture.py" --objects "$w"
"$w/check" >"$w/guard.log"
"$w/bench" --check >"$w/check.log"
for compiler in cc c++ g++; do "$compiler" --version | sed -n '1p'; done >"$w/tools"
(cd "$w" && sha256sum --quiet -c "$d/sources.sha256")
(cd "$d" && sha256sum --quiet -c "$w/inputs.sha256")
(cd "$w" && sha256sum variants.S variants.o check bench guard.log check.log tools inputs.sha256) >"$w/native.sha256"
cat "$w/guard.log" "$w/check.log"
