#!/usr/bin/env bash
# From the repository root, after direct.sh. Use the same three arguments.
set -euo pipefail
s=$(realpath "$1")
old=$(realpath "$2")
w=$(realpath "$3")
r=$(cd "$(dirname "$0")" && pwd)
p=results/desktop/avx512/windows-paired
export TMPDIR="$w" PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
test -f "$w/maximum/objects.json" && test -f "$w/softmax/objects.json" || exit 2
if [[ ! -e "$w/kv" ]];then bash "$p/leaf.sh" "$s" "$p/probe" "$w/kv";fi
cmp "$w/kv/external.obj" "$w/OFF/kv512_external.obj"
for tag in linux desktop-avx2;do
    flag=OFF
    if [[ $tag == desktop-avx2 ]];then flag=ON;fi
    cmake -S "$s/src/desktop" -B "$s/build/$tag" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DLLMCPU_TEST_AVX2_ONLY="$flag" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
done
python3 -BuS "$r/graphs.py" "$s" "$old" "$w"
