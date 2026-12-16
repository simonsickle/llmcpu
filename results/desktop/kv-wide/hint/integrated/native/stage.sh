set -euo pipefail
source .venv/bin/activate
export TMPDIR=/dev/shm PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
p=local-runs/slot89/bundle89
x=local-runs/slot87/kvhint87
r=local-runs/slot90/release90
s=local-runs/index-check/release90
out=/dev/shm/llmcpu-release90
test ! -e "$r" && test ! -e "$s" && test ! -e "$out" || exit 1
mkdir -p "$r" "$out"
test -e "$p/frozen" && test -e "$x/frozen"
export GIT_INDEX_FILE="$PWD/$r/proposed.index"
cp "$p/base" "$r/base"
cp "$p/tree" "$r/launcher"
cp "$x/tree" "$r/hint"
test "$(cat "$r/launcher")" = 1949e3ac26a26697e717b4801251aab0c3b18fcd93e81eb80901214be50fb5d5
test "$(cat "$r/hint")" = 293befc11f19a086f2a6e54ea605b891b06787465f669f9b0dc9326ffbea9474
gzip -dc results/desktop/batching/rebuild89/source/release.patch.gz|cmp - "$p/release.patch"
git read-tree "$(cat "$r/launcher")"
git apply --cached --whitespace=error-all "$x/launcher-to-hinted.patch"
git write-tree > "$r/native"
git diff --cached --exit-code "$(cat "$r/hint")" -- src scripts/local.py tests/kquants.cpp tests/paired_attention.inc tests/prefetch_attention.inc
git diff --binary --cached "$(cat "$r/hint")"|cmp - "$p/overlay.patch"
git diff --binary --cached "$(cat "$r/launcher")"|cmp - "$x/launcher-to-hinted.patch"
git apply --cached --whitespace=error-all local-runs/slot87/restricted.patch
git write-tree > "$r/tree"
git diff --cached --name-only "$(cat "$r/hint")" > "$r/changed"
printf '%s\n' scripts/batch_prompts.py scripts/build_desktop.sh src/desktop/CMakeLists.txt tests/test_partial_prefix.py |cmp - "$r/changed"
for name in native hint launcher base;do
  git diff --cached --check "$(cat "$r/$name")"
  git diff --cached --binary "$(cat "$r/$name")" > "$r/$name-to-final.patch"
done
git diff --cached --stat "$(cat "$r/base")"|tail -1
cat "$r/native" "$r/tree"
sha256sum "$r"/*.patch
bash local-runs/index-check.sh release90
python3 -BS local-runs/slot51/compare.py release90
for name in scripts/build_desktop.sh src/desktop/CMakeLists.txt;do
  cmp "$s/$name" "/dev/shm/avx2ops87hint/src/$name"
done
diff -qr /dev/shm/avx2ops87hint/src/src "$s/src"
for name in scripts/batch_prompts.py tests/test_partial_prefix.py;do
  cmp "$s/$name" "local-runs/index-check/bundle89/$name"
done
git archive "$(cat "$r/tree")" examples/gpt-oss-fact.jsonl |tar -x -C "$s"
ln -s "$PWD/models" "$s/models"
ln -s "$out" "$s/build"
git diff --cached --name-only "$(cat "$r/base")" > "$r/release-files"
(cd "$s" && xargs sha256sum) < "$r/release-files" > "$r/release.sha256"
test "$(wc -l < "$r/release-files")" = 25
cat "$r/release.sha256"
touch "$r/ready"
