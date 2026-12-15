#!/usr/bin/env bash
# Run from the patched repository root. Inputs are the desktop build and a fresh output path.
set -euo pipefail
if [[ $# != 2 || ! ${CHECK_CPU:-} =~ ^[0-9]+$ ]]; then
    echo "Usage: CHECK_CPU=N bash replay.sh DESKTOP_BUILD NEW_OUTPUT" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
build=$(cd "$1" && pwd)
out=$2
exe="$build/bin/check-kquants"
export CHECK_CPU
test -x "$exe"
python3 -BS "$here/../verify.py" --after .
mkdir "$out"
sha256sum "$exe" >"$out/bin.sha256"

run_check() {
    local label=$1
    shift
    echo "Running $label"
    if ! taskset -c "$CHECK_CPU" "$@" >"$out/$label.log" 2>&1; then
        tail -n 20 "$out/$label.log" >&2
        exit 1
    fi
}
for mode in 0 1 2 3; do
    run_check "kq4-$mode" env -i PATH="$PATH" LLMCPU_Q40_TAIL="$mode" LLMCPU_TRACE=1 LLMCPU_STOCK=0 \
        "$exe" --q40-prompt256
done
run_check kq8 env -i PATH="$PATH" LLMCPU_Q8_TAIL=1 LLMCPU_STOCK=0 LLMCPU_TRACE=1 "$exe"
run_check legacy env -i PATH="$PATH" LLMCPU_Q8_TAIL=1 LLMCPU_Q40_TAIL=3 LLMCPU_AVX512=0 \
    LLMCPU_VNNI=0 LLMCPU_TRACE=1 LLMCPU_STOCK=0 "$exe"
run_check q4-guard bash "$here/q4-guard.sh" "$PWD" "$build" "$out/q4-guard"
run_check q8-build bash "$here/build.sh" "$PWD" "$build" "$out/q8" guard
run_check q8-guard bash "$here/check.sh" "$out/q8" "$out/q8/checks"
sha256sum -c "$out/bin.sha256"
sha256sum "$out/q4-guard" "$out/q8/guard" >>"$out/bin.sha256"
python3 -BS "$here/../verify.py" --run "$out"
