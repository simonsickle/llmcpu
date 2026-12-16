#!/usr/bin/env bash
# From the checkout root, pass the updated candidate source and a new directory.
set -euo pipefail
src=$1
out=$2
d=$(cd "$(dirname "$0")" && pwd)
p=results/desktop/grammar-qwen/forecast
s=$src/src/desktop
mkdir "$out"
bash "$p/trace.sh" "$src" "$out/original"
sha256sum "$d"/{patch.py,fence.cpp,trace.sh} "$s"/{row_forecast.hpp,schema_forecast.hpp,splice.hpp,suffix.hpp} >"$out/inputs.sha256"
for mode in native sanitized;do
    flags=(-O3 -DNDEBUG)
    if [[ $mode == sanitized ]];then
        flags=(-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all)
    fi
    g++ -std=c++17 "${flags[@]}" -Wall -Wextra -Werror -I"$s" "$d/fence.cpp" -o "$out/$mode"
    env -i PATH="$PATH" LC_ALL=C "$out/$mode" 2>&1 |tee "$out/$mode.log"
    test "$(grep -c '^PASS ' "$out/$mode.log")" = 2
done
cmp "$out"/{native,sanitized}.log
sha256sum -c --quiet "$out/inputs.sha256"
(cd "$out" && sha256sum inputs.sha256 original/SHA256SUMS native sanitized native.log sanitized.log >SHA256SUMS)
