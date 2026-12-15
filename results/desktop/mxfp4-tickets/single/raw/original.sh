#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 TMPDIR=/dev/shm PYTHONDONTWRITEBYTECODE=1
d=local-runs/mx18
u=local-runs/decode61
k=$1
name=decode61-$k
opt=()
case "$k" in
    proof) :;;
    time) opt=(--proof "$d/decode61-proof.json");;
    *) exit 1;;
esac
if [[ -n "${2:-}" ]];then name="$name-$2";fi
test ! -e "$d/$name.log" && test ! -e "$d/$name.json"
echo "$(date -u +%T) start $name"
taskset -c 0,2,4 python3 -BuS "$u/run.py" --phase "$k" "${opt[@]}" --out "$d/$name.json" >"$d/$name.log" 2>&1 || { tail -18 "$d/$name.log" |cut -c1-185; exit 1; }
taskset -c 1 python3 -BS "$u/run.py" --audit "$d/$name.json" "${opt[@]}" |cmp - <(tail -n +2 "$d/$name.log")
echo "$(date -u +%T) $name 0"
tail -16 "$d/$name.log"|cut -c1-185
