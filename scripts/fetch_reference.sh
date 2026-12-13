#!/usr/bin/env bash
# Fetch the pinned GGUF writer and optional reference CPU source.
set -euo pipefail
dir=${1:-.deps/llama.cpp-v1.1.1}
if [[ ! -f "$dir/CMakeLists.txt" ]]; then
    archive="$dir.tar.gz"
    mkdir -p "$dir"
    if [[ ! -f "$archive" ]]; then
        curl -fLsS --retry 3 https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/v1.1.1 -o "$archive.part"
        mv "$archive.part" "$archive"
    fi
    printf '%s  %s\n' fc070bab744397dba8bff7caf1b14346ff6305418da6a456ac5b74e293e4ed7b "$archive" | sha256sum -c -
    tar xzf "$archive" --strip-components=1 -C "$dir"
fi
