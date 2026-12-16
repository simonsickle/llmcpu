#!/usr/bin/env bash
# One invocation per experiment. Pin the shell to a single quiet CPU.
set -euo pipefail
export LC_ALL=C
d=$(cd "$(dirname "$0")" && pwd)
native=$1
out=$2
mode=${3:-quick}
test ! -e "$out" && test ! -L "$out" || exit 2
mkdir -p "$out"
(cd "$native" && sha256sum -c --quiet binary.sha256 guards.sha256)
(cd "$d" && sha256sum -c --quiet -) <"$native/probe.sha256"
cp "$native"/{binary,guards,probe}.sha256 "$out/"
run() {
    local file="$out/$1-$2-$3-$4-$5-$6-$7-$8.jsonl"
    test ! -e "$file" || exit 2
    env -i PATH="$PATH" LLMCPU_STOCK=0 "$native/probe" time "$@" >"$file"
    tail -1 "$file"
}
case "$mode" in
    quick)
        for n in 8 5 7 6;do
            run 2880 128 "$n" 1 12 128 1 "$((9700+n))"
            run 2880 128 "$n" 16 12 128 4 "$((9711+n))"
        done
        ;;
    stream)
        for n in 8 5 7 6;do
            run 2880 128 "$n" 512 12 512 1 "$((9773+n))"
        done
        ;;
    confirm)
        for rows in 128 64;do
            for step in 1 4;do
                for banks in 1 512;do
                    run 2880 "$rows" 8 "$banks" 24 512 "$step" "$((9813+banks+rows+step))"
                done
            done
        done
        ;;
    custom)
        test "$#" = 11 || exit 2
        shift 3
        run "$@"
        ;;
    *) exit 2;;
esac
(cd "$native" && sha256sum -c --quiet binary.sha256 guards.sha256)
(cd "$d" && sha256sum -c --quiet -) <"$native/probe.sha256"
(cd "$out" && sha256sum *.sha256 *.jsonl >SHA256SUMS)
python3 -BS "$d/summarize.py" "$out" --native "$native"
