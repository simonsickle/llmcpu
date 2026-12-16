set -euo pipefail
source .venv/bin/activate
export TMPDIR=/dev/shm PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
root=$PWD
tag=$1
old=$2
d=local-runs/slot75/$tag
sources=local-runs/$4
targets=(llama-server check-desktop-logits)
stage=local-runs/index-check/raw17
snap=local-runs/index-check/$tag
build=$stage/build/stage
bin=build/$tag
mkdir -p "$d"
export GIT_INDEX_FILE="$root/$d/proposed.index"
if ! test -e "$d/tree";then
  base=$(git rev-parse "$3");echo "$base" >"$d/base"
  git read-tree "$base"
  cp "$sources/candidate.patch" "$d/author.patch"
  git apply --cached "$d/author.patch"
  git diff --cached --check "$base"
  git diff --cached --binary "$base" >"$d/release.patch"
  git write-tree >"$d/tree"
fi
test "$(git write-tree)" = "$(cat "$d/tree")"
git diff --cached --check "$(cat "$d/base")"
git diff --cached --binary "$(cat "$d/base")"|cmp - "$d/release.patch"
step() {
 local label=$1
 shift
 echo "$(date -u +%T) $tag $label"
 "$@" >"$d/$label.log" 2>&1 || { tail -24 "$d/$label.log"|cut -c1-205;exit 1; }
 tail -2 "$d/$label.log" |cut -c1-153
}
if ! test -d "$snap";then
 step python bash local-runs/index-check.sh "$tag"
fi
step hash python -B local-runs/slot51/compare.py "$tag"
if [[ "${CHECK_ONLY:-0}" == 1 ]];then echo "Preflight complete";exit 0;fi
mkdir -p "$snap/build/linux" "$bin"
test -e "$snap/models" || ln -s "$root/models" "$snap/models"
step park python -B local-runs/slot46/park-stage.py "$old" "$tag"
step sync python -B local-runs/update-stage.py "$tag"
step compile cmake --build "$build" --target "${targets[@]}" check-kquants --parallel "${JOBS:-3}"
for f in "${targets[@]}";do
 test ! -e "$bin/$f"
 mv "$build/bin/$f" "$bin/"
done
test -e "$snap/build/linux/bin" || ln -s "$root/$bin" "$snap/build/linux/bin"
step version "$bin/llama-server" --version
step guard bash -c 'strings "$1" |grep -F -e "llmcpu prefix blocks " -e "llmcpu_prefix_block"' -- "$bin/llama-server"
for entry in 'llmcpu prefix blocks ' 'llmcpu_prefix_block';do grep -qF "$entry" "$d/guard.log";done
step wide-marker bash -c 'strings "$1" |grep -F -e "llmcpu paired KV AVX-512" -e "LLMCPU_KV512"' -- "$bin/llama-server"
for entry in 'llmcpu paired KV AVX-512' 'LLMCPU_KV512';do grep -qF "$entry" "$d/wide-marker.log";done
step demand-marker bash -c 'strings "$1" |grep -F -e "llmcpu raw down " -e "LLMCPU_RAW_DOWN" -e "LLMCPU_RAW_DOWN_TIME"' -- "$bin/llama-server"
for e in "llmcpu raw down " "LLMCPU_RAW_DOWN" "LLMCPU_RAW_DOWN_TIME";do grep -qF "$e" "$d/demand-marker.log";done
step identity python3 -BS "$sources/prepare.py" --source "$snap"
step window-build c++ -std=c++17 -Wall -Wextra -Werror "$snap/tests/slot_windows.cpp" -o "$d/window"
step window "$d/window"
step blocks-build c++ -std=c++17 -Wall -Wextra -Werror -I"$snap/src/desktop" results/desktop/batching/prefix-blocks/limit.cpp -o "$d/blocks"
step blocks "$d/blocks"
step ungrouped "$build/bin/check-kquants"
step kv512 env LLMCPU_STOCK=0 LLMCPU_KV512=1 "$build/bin/check-kquants"
sha256sum "$build/bin/check-kquants" >"$d/checker.sha256"
sha256sum "$bin"/* >"$d/binaries.sha256"
step binaries sha256sum -c "$d/binaries.sha256"
touch "$d/frozen"
echo "$(date -u +%T) $tag complete"
