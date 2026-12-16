#!/usr/bin/env bash
# Use from the checkout root in the existing Zig and GCC build environment.
set -euo pipefail
s=$(realpath "$1")
old=$(realpath "$2")
w=$(realpath -m "$3")
d=$(cd "$(dirname "$0")" && pwd)
p=results/desktop/avx512/windows-paired
test ! -e "$w" && test ! -L "$w" || exit 2
mkdir "$w"
export TMPDIR="$w" PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
python3 -BS "$d/checks.py" "$w/checks"
h=$w/checks
for mode in OFF ON;do
    b=$w/$mode
    bash "$p/cross.sh" "$b" "$s" "$mode"
    if [[ $mode == OFF ]];then
        ninja -C "$b" -j1 fa512_external.obj
        ninja -C "$b" -t query fa512_external.obj | grep -F "fa512_max.inc"
        ninja -C "$b" -t query fa512_external.obj | grep -F "fa512_softmax.inc"
    fi
    python3 -B "$p/consumer.py" "$s" "$b" "$mode"
    python3 -B "$h/consumer.py" "$s" "$b" "$mode"
done
bash "$h/run.sh" "$s" "$w/direct" "$w/OFF/fa512_external.obj"
obj=$w/direct/external.o
bash "$h/maximum.sh" "$s" "$old/build/linux" "$w/maximum" "$obj"
python3 -BS "$h/objects.py" "$w/direct/external.obj" "$obj" --reference "$w/OFF/fa512_external.obj" \
    --caller "$w/maximum/maximum" |tee "$w/maximum/objects.json"
(cd "$w/direct" && sha256sum -c --quiet receipts.sha256)
(cd "$w/maximum" && sha256sum -c --quiet receipts.sha256)
bash "$h/softmax.sh" "$s" "$old/build/linux" "$w/softmax" "$obj"
python3 -BS "$h/objects.py" "$w/direct/external.obj" "$obj" --reference "$w/OFF/fa512_external.obj" \
    --caller "$w/softmax/softmax" |tee "$w/softmax/objects.json"
(cd "$w/softmax" && sha256sum -c --quiet receipts.sha256)
cmp "$w/direct/external.obj" "$w/OFF/fa512_external.obj"
echo PASS Windows prompt maximum and softmax, build graphs, ABI and arithmetic
