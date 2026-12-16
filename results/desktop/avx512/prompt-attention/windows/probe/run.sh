#!/usr/bin/env bash
# From the project root: run.sh SOURCE_EXPORT FRESH_OUTPUT [CMAKE_OBJECT]
set -euo pipefail
test "$#" = 2 || test "$#" = 3 || exit 2
d=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "$1/src/desktop")
out=$(realpath -m "$2")
test ! -e "$2" && test ! -L "$2" && mkdir "$out" || exit 2
export TMPDIR=${TMPDIR:-/dev/shm} LC_ALL=C PYTHONDONTWRITEBYTECODE=1
compare=()
inputs=("$d"/{run.sh,objects.py,probe.cpp,registers.S}
        "$src"/{fa512_external.cpp,fa512_external.h,fa512_math.inc}
        results/desktop/avx512/windows-paired/probe/objects.py)
if [[ $# == 3 ]]; then
    compare=(--reference "$3")
    inputs+=("$3")
fi
sha256sum "${inputs[@]}" >"$out/inputs.sha256"
python3 -m ziglang version
python3 -m ziglang cc -target x86_64-windows-msvc -std=c++17 -ffreestanding \
    -fno-exceptions -fno-rtti -fno-stack-protector -fno-function-sections \
    -fno-data-sections -ffp-contract=off -Wno-unused-command-line-argument -g0 -O3 \
    -c "$src/fa512_external.cpp" -o "$out/external.obj"
python3 -BS "$d/objects.py" "$out/external.obj" "${compare[@]}"
objcopy -O elf64-x86-64 --only-section=.text --strip-symbol=_fltused \
    "$out/external.obj" "$out/external.o"
audit=(python3 -BS "$d/objects.py" "$out/external.obj" "$out/external.o" "${compare[@]}")
"${audit[@]}"
args=()
case "${WIN_PROBE_REGISTERS:-1}" in
    1) args=(-DCHECK_WIN64_REGISTERS=1 "$d/registers.S");;
    0) echo "Skipping optional Win64 register checks";;
    *) exit 2;;
esac
g++ -std=c++17 -O2 -Wall -Wextra -Werror -mfma -fno-tree-vectorize \
    -fno-fast-math -ffp-contract=off -maccumulate-outgoing-args \
    -DLLMCPU_FA512_MS_ABI=1 -I"$src" "$d/probe.cpp" "${args[@]}" \
    "$out/external.o" -Wl,-z,noexecstack -o "$out/probe"
"${audit[@]}" --caller "$out/probe" | tee "$out/objects.json"
"$out/probe" | tee "$out/run.log"
sha256sum --quiet -c "$out/inputs.sha256"
"${audit[@]}" --caller "$out/probe" | cmp - "$out/objects.json"
(cd "$out" && sha256sum inputs.sha256 external.obj external.o objects.json probe run.log >receipts.sha256)
echo "PASS Windows prompt object and Linux ABI comparison"
