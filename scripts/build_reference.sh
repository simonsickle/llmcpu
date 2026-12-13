#!/usr/bin/env bash
# Build the native CPU-only reference and the optional comparison programs.
set -euo pipefail
dir=${1:-.deps/llama.cpp-v1.1.1}
jobs=${JOBS:-4}
scripts/fetch_reference.sh "$dir"
cmake -S "$dir" -B "$dir/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$dir/build" -j "$jobs" --target llama llama-bench llama-quantize
make LLAMA="$dir" -B -j "$jobs" build/llama-reference build/check-compat
build/check-compat
