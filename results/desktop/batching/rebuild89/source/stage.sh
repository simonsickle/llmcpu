set -euo pipefail
source .venv/bin/activate
export TMPDIR=/dev/shm PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
d=local-runs/slot89/bundle89
authored=local-runs/slot89/authored
p=local-runs/slot83/bundle83
snap=local-runs/index-check/bundle89
test ! -e "$d"
mkdir -p "$d"
export GIT_INDEX_FILE="$PWD/$d/proposed.index"
cp "$p/base" "$d/base"
cp "$p/tree" "$d/previous"
git read-tree "$(cat "$d/previous")"
for f in scripts/batch_prompts.py tests/test_partial_prefix.py;do
    mode=$(git ls-files --stage -- "$f"|cut -d' ' -f1)
    h=$(git hash-object -w --no-filters "$authored/$f")
    git update-index --cacheinfo "$mode,$h,$f"
done
git write-tree > "$d/tree"
git diff --cached --check "$(cat "$d/base")"
git diff --cached --binary "$(cat "$d/previous")" > "$d/overlay.patch"
git diff --cached --binary "$(cat "$d/base")" > "$d/release.patch"
git diff --cached --exit-code "$(cat "$d/previous")" -- src scripts/local.py tests/kquants.cpp
sha256sum "$authored"/{scripts/batch_prompts.py,tests/test_partial_prefix.py} "$d"/{overlay.patch,release.patch}
cat "$d/tree"
bash local-runs/index-check.sh bundle89 > "$d/python.log" 2>&1 || { tail -28 "$d/python.log"|cut -c1-149;exit 1; }
tail -4 "$d/python.log"
python3 -BS local-runs/slot51/compare.py bundle89
for f in scripts/batch_prompts.py tests/test_partial_prefix.py;do cmp "$snap/$f" "$authored/$f";done
diff -qr local-runs/index-check/bundle83/src "$snap/src"
ln -s "$PWD/models" "$snap/models"
mkdir -p "$snap/build/linux"
ln -s "$PWD/build/bundle76" "$snap/build/linux/bin"
sha256sum -c local-runs/slot82/bundle76/binaries.sha256
touch "$d/frozen"
