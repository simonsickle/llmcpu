#!/usr/bin/env bash
# Recheck the two Linux builds with the archived prompts on CPUs 0,2,4.
set -euo pipefail
p=results/desktop/batching/prefix-blocks
release=$p/release
out=${1:?supply a new results directory}
mkdir "$out"
test ! -f build/desktop/bin/llama-server
python3 -BS "$release/verify.py" --source .
normal=build/linux/bin/llama-server
narrow=build/desktop-avx2/bin/llama-server
sha256sum "$normal" "$narrow" > "$out/servers.sha256"
cpu=(taskset -c 0,2,4 python3 -BuS)
run() {
    local name=$1
    shift
    echo "$(date -u +%T) $name"
    sha256sum -c "$out/servers.sha256"
    "$@" --out "$out/$name.json" > "$out/$name.log" 2>&1 || {
        tail -20 "$out/$name.log" >&2
        exit 1
    }
    tail -2 "$out/$name.log"
    sha256sum -c "$out/servers.sha256"
}
for m in qwen3-0.6b granite-moe; do
    run "reuse51-cli-smoke_$m" "${cpu[@]}" "$release/commands/run.py" "$m" \
        --repo . --server-sha "$(awk 'NR==1 {print $1}' "$out/servers.sha256")" --steps 8 --smoke
done
for target in directory avx2; do
    opts=(--binary "$normal")
    if [[ "$target" == avx2 ]]; then opts=(--avx2 --binary "$narrow"); fi
    for m in qwen3-0.6b granite-moe; do
        run "reuse51-${target}_$m" "${cpu[@]}" "$p/run.py" "$m" --repo . "${opts[@]}" \
            --weights mapped --scores --steps 8 --scenario directory
    done
done
python3 -BS "$release/verify.py" --source .
python3 -BS "$release/rebuild/check.py" --fresh "$out"
