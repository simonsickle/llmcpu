#!/usr/bin/env bash
# Supply the patched export and a new scratch directory.
set -euo pipefail
s=$1/src/desktop
out=$2
d=$(cd "$(dirname "$0")" && pwd)
mkdir "$out"
cmp "$s/schema_forecast.hpp" "$d/schema_forecast.hpp"
sha256sum "$d"/{trace.sh,trace.cpp,patch.py} "$s"/{CMakeLists.txt,suffix.hpp,suffix.cpp,splice.hpp,row_forecast.hpp,schema_forecast.hpp} >"$out/inputs.sha256"
for mode in native sanitized;do
    flags=(-O3 -DNDEBUG)
    if [[ $mode == sanitized ]];then
        flags=(-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all)
    fi
    g++ -std=c++17 "${flags[@]}" -Wall -Wextra -Werror -I"$s" "$d/trace.cpp" -o "$out/$mode"
    env -i PATH="$PATH" LC_ALL=C LLMCPU_STOCK=0 LLMCPU_STABLE=15 LLMCPU_SUFFIX=schema \
        LLMCPU_SCHEMA_SOURCE=1 LLMCPU_QWEN_GRAMMAR=qwen3-0.6b "$out/$mode" 2>&1 |tee "$out/$mode.log"
    test "$(grep -c '^PASS ' "$out/$mode.log")" = 3
done
cmp "$out"/{native,sanitized}.log
sha256sum --quiet -c "$out/inputs.sha256"
(cd "$out" && sha256sum inputs.sha256 native sanitized native.log sanitized.log >SHA256SUMS)
