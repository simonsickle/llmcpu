#!/usr/bin/env bash
set -euo pipefail
w=$1
cpu=$2
[[ $cpu =~ ^[0-9]+$ ]]
set -C
(cd "$w" && sha256sum --quiet -c native.sha256)
printf '%s\n' "$cpu" >"$w/cpu"
taskset -c "$cpu" "$w/bench" --time >"$w/timings.tsv"
(cd "$w" && sha256sum --quiet -c native.sha256 && sha256sum timings.tsv) >"$w/timing.sha256"
