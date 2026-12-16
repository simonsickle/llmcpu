#!/usr/bin/env bash
# Run one fresh sweep on the selected logical CPU, retaining incomplete attempts.
set -euo pipefail
export LC_ALL=C
w=$(cd "$1" && pwd)
cpu=$2
[[ $cpu =~ ^(0|[1-9][0-9]*)$ ]]
set -C
(cd "$w" && sha256sum --quiet -c native.sha256)
printf '%s\n' "$cpu" >"$w/cpu"
taskset -c "$cpu" "$w/bench" --time >"$w/timings.tsv"
(cd "$w" && sha256sum --quiet -c native.sha256 && sha256sum timings.tsv cpu) >"$w/timing.sha256"
