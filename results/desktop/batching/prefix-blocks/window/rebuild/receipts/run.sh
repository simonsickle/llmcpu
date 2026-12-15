set -euo pipefail
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 TMPDIR=/dev/shm PYTHONDONTWRITEBYTECODE=1
d=local-runs/mx18
v=local-runs/window-live62
s=local-runs/index-check/window62
sha256sum -c local-runs/slot57/root/binaries.sha256
for what in "$@";do
    k=${what%%-*}
    m=${what#*-}
    o=()
    case "$k" in
        avx512) b=build/linux/bin/llama-server;;
        avx2) b=build/desktop-avx2/bin/llama-server;o+=(--avx2);;
        *) exit 1;;
    esac
    case "${m%%-*}" in
       q3) name=qwen3-0.6b;;
       granite) name=granite-moe;;
       *) exit 1;;
    esac
    job=window62-$what
    test ! -e "$d/$job.log" && test ! -e "$d/$job.json"
    echo "$(date -u +%T) start $job"
    taskset -c 0,2,4 python3 -BuS "$v/run.py" "$name" --repo "$s" --steps 8 --binary "$b" "${o[@]}" --out "$d/$job.json" > "$d/$job.log" 2>&1 || { tail -18 "$d/$job.log"|cut -c1-182;exit 1; }
    taskset -c 1 python3 -BS "$v/check.py" --operator "$s" "$d/$job.json"
    tail -4 "$d/$job.log"|cut -c1-158
    echo "$(date -u +%T) $job 0"
done
sha256sum -c local-runs/slot57/root/binaries.sha256
