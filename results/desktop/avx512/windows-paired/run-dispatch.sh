#!/usr/bin/env bash
# Exercise each generated caller with linked GGML static libraries.
set -euo pipefail
src=$(realpath "$1")
original=$(realpath "$2")
build=$(realpath "$3")
coff=$(realpath "$4")
work=$(realpath -m "$5")
d=$(cd "$(dirname "$0")" && pwd)
old="$PWD/results/desktop/kv-wide/long"
mkdir "$work"
python3 -BS "$d/dispatch.py" "$src" "$build" "$work" "$coff" "$original"
cp "$old/partial.cpp" "$work/"
sed 's/-Wl,--start-group/-Wl,-z,noexecstack -Wl,--start-group/' "$old/guard.sh" > "$work/guard.sh"
grep -q -- '-Wl,-z,noexecstack' "$work/guard.sh"
cp "$d/after.sha256" "$work/"
for name in external normal restricted;do
    guard=wide
    if [[ "$name" == restricted ]];then guard=restricted;fi
    echo "Checking $name"
    bash "$work/guard.sh" "$src" "$work/$name" "$work/proof-$name" "$guard"
    (cd "$work/proof-$name" && sha256sum -c --quiet receipts.sha256)
done
