#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
out=$1
test ! -e "$out/guards"
sha256sum -c "$d/source.sha256" "$out/static.sha256" "$out/driver.sha256"
(cd "$out" && sha256sum -c binaries.sha256)
mkdir "$out/guards"
run_guard() {
    local name=$1 expected=$2
    shift 2
    taskset -c "${CHECK_CPU:-1}" env -i PATH="$PATH" "$@" "$out/guard" "$expected" \
        >"$out/guards/$name.log" 2>&1 || { tail -15 "$out/guards/$name.log"; exit 1; }
    grep '^PASS q8-single ' "$out/guards/$name.log"
}
run_guard normal on LLMCPU_STOCK=0
for flag in STOCK=1 NO_PAIRS=1 NO_GROUPS=1 NO_OFFSETS=1 NO_SGEMM=1 AVX512=0 AVX512=256 \
            VNNI=0 STREAM_ROWS=0 Q8_ONE_GRAIN=0 Q8_ONE_GRAIN=bad; do
    run_guard "$flag" off "LLMCPU_$flag"
done
(cd "$out" && sha256sum -c binaries.sha256 && sha256sum guards/*.log > guards.sha256)
