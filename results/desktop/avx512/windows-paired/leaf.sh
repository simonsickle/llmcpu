#!/usr/bin/env bash
set -euo pipefail
export TMPDIR=/dev/shm
src=$1
d=$2
w=$3
test ! -e "$w" && mkdir "$w" || exit 1
python3 -m ziglang cc -target x86_64-windows-msvc -std=c++17 -ffreestanding \
  -fno-exceptions -fno-rtti -fno-stack-protector -fno-function-sections \
  -fno-data-sections -ffp-contract=off -Wno-unused-command-line-argument -g0 -O3 \
  -c "$src/src/desktop/kv512_external.cpp" -o "$w/external.obj"
python3 -BuS "$d/objects.py" "$w/external.obj"
objcopy -O elf64-x86-64 --only-section=.text --strip-symbol=_fltused "$w/external.obj" "$w/external.o"
python3 -BuS "$d/objects.py" "$w/external.obj" "$w/external.o"
g++ -std=c++17 -O2 -fno-fast-math -ffp-contract=off -maccumulate-outgoing-args -Wl,-z,noexecstack \
  "$d/probe.cpp" "$w/external.o" -o "$w/probe"
"$w/probe"
