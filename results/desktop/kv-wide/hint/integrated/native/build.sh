set -euo pipefail
source .venv/bin/activate
export TMPDIR=/dev/shm PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 JOBS=1
root=$PWD
r=$root/local-runs/slot90/release90
s=$root/local-runs/index-check/release90
out=$s/build/linux
guard=/dev/shm/guard90
echo "$$" > "$r/build-pid"
echo "$(date -u +%T) starting fresh release build"
test -f "$r/ready"
test "$(readlink "$s/build")" = /dev/shm/llmcpu-release90
test ! -e "$out" && test ! -e "$guard" || exit 1
(cd "$s" && sha256sum -c --quiet "$r/release.sha256" && bash scripts/build_desktop.sh --offline)
echo "$(date -u +%T) checking dispatch"
(cd "$out" && sha256sum bin/{check-kquants,check-desktop-logits,llama-server,llama-bench,pack-palette,fit-screen}) >"$r/binaries.sha256"
cat "$r/binaries.sha256"
for mode in wide hinted fallback;do
    flags=(LLMCPU_KV512=1)
    if [[ "$mode" != wide ]];then flags+=(LLMCPU_KV512_PREFETCH=1);fi
    if [[ "$mode" == fallback ]];then flags+=(LLMCPU_AVX512=0 LLMCPU_VNNI=0);fi
    env -i PATH="$PATH" TMPDIR=/dev/shm LLMCPU_STOCK=0 "${flags[@]}" "$out/bin/check-kquants" >"$r/$mode.log" 2>&1 || { tail -18 "$r/$mode.log" ;exit 1; }
    grep -E 'Paired KV|KV layout|checks passed|passed\.' "$r/$mode.log"|tail -14
done
bash results/desktop/kv-wide/hint/guard.sh "$s" "$out" "$guard" wide
(cd "$guard" && sha256sum -c --quiet receipts.sha256)
(cd "$out" && sha256sum -c --quiet "$r/binaries.sha256")
(cd "$s" && sha256sum -c --quiet "$r/release.sha256")
GIT_INDEX_FILE="$r/proposed.index" python3 -BS local-runs/slot51/compare.py release90
"$out/bin/llama-server" --version
touch "$r/native-passed"
echo "$(date -u +%T) full native tests and isolated guard passed"
