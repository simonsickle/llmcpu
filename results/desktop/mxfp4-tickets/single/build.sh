#!/usr/bin/env bash
# GNU linker wrapping only. Never modify the production libraries or server.
set -euo pipefail
test "$#" = 1 || { echo "Pass a fresh output directory." >&2; exit 2; }
dest=$1
src=$(cd "$(dirname "$0")" && pwd)
test "$(git -C .deps/llama.cpp rev-parse HEAD)" = 88405c1afe4557e6e90e078650d94d61a3a568aa
sha256sum -c "$src/archives.sha256"
sha256sum -c "$src/sources.sha256"
mkdir "$dest"
lib=build/linux/llama
ggml=$lib/ggml/src
archives=("$lib/src/libllama.a" "$ggml/libggml.a" "$ggml/libggml-cpu.a" "$ggml/libggml-base.a")
for mode in proof time; do
    options=()
    if [[ $mode == proof ]]; then
        options=(-DROW_PROBE -Wl,--wrap=llmcpu_pairs)
    fi
    "${CXX:-c++}" -O3 -DNDEBUG -std=c++17 -Wall -Wextra -pthread -DGGML_USE_CPU \
        -I.deps/llama.cpp/include -I.deps/llama.cpp/ggml/include -Isrc/desktop \
        "${options[@]}" "$src/replay.cpp" \
        -Wl,--wrap=llmcpu_mx_strip -Wl,--wrap=llmcpu_hint \
        -Wl,--start-group "${archives[@]}" -Wl,--end-group -ldl -lm -lcrypto -o "$dest/$mode"
    nm --defined-only "$dest/$mode" | awk -v mode="$mode" '
        $3=="llmcpu_mx_strip" {real++}
        $3=="__wrap_llmcpu_mx_strip" {wrap++}
        $3=="llmcpu_hint" {hint++}
        $3=="__wrap_llmcpu_hint" {observer++}
        $3=="llmcpu_pairs" {pairs++}
        $3=="__wrap_llmcpu_pairs" {coverage++}
        END {if(real!=1 || wrap!=1 || hint!=1 || observer!=1 || pairs!=1 || coverage+0!=(mode=="proof")) exit 1}'
done
sha256sum -c "$src/archives.sha256"
sha256sum -c "$src/sources.sha256"
sha256sum "$dest/proof" "$dest/time" "$src/replay.cpp" "$src/build.sh" "${archives[@]}" >"$dest/build.sha256"
sha256sum -c "$dest/build.sha256"
cat "$dest/build.sha256"
