#!/usr/bin/env bash
# From the repository root. Requires GNU binutils, patch, CMake, Ninja and the local b13171 dependency.
set -euo pipefail
export LC_ALL=C
d=$(cd "$(dirname "$0")" && pwd)
work=$(realpath -m "$1")
mkdir "$work"
desktop="$PWD/results/desktop"
base=1a9d2f66b7aa6d164b1e86667995902716d1fa0527220c4b041ffeae44504045
python3 -BS "$d/verify.py"
for name in before after normal hint; do
    src="$work/$name/src"
    build="$work/$name/build"
    mkdir -p "$src/examples"
    ref=$base
    if [[ $name == hint ]]; then ref=7e42badc378ba05b8f6945462c9076e14f4addf551d8827c96bdf1873d0e98cd; fi
    git archive "$ref" src scripts tests Makefile README.md DESKTOP.md llmcpu.ps1 | tar -x -C "$src"
    ln -s "$PWD/.deps" "$src/.deps"
    if [[ $name == hint ]]; then
        for file in batching/rebuild83/source/release.patch.gz kv-wide/hint/release.patch.gz; do
            gzip -dc "$desktop/$file" | patch -d "$src" -p1 -F0 --batch --forward -s
        done
        (cd "$src" && sha256sum --quiet -c "$desktop/kv-wide/hint/sources.sha256")
    fi
    if [[ $name != before ]]; then
        gzip -dc "$d/restricted.patch.gz" | patch -d "$src" -p1 -F0 --batch --forward -s
    fi
    mode=ON
    if [[ $name == normal ]]; then mode=OFF; fi
    cmake -S "$src/src/desktop" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DLLMCPU_TEST_AVX2_ONLY="$mode" >"$work/$name/configure.log" 2>&1
    ninja -C "$build" -j 1 llama/ggml/src/CMakeFiles/ggml-cpu.dir/__/__/__/desktop-ops.cpp.o
done
python3 -BS "$d/verify.py" "$work"/{before,after,normal,hint}/build
