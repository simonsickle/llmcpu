#!/usr/bin/env bash
# Run from the project root. No changes to the original server or build tree.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
out=${1:?supply a fresh output directory}
base=build/linux
test ! -e "$out"
mkdir -p "$out"
obj=$base/llama/tools/server/CMakeFiles/llama-server.dir/main.cpp.o
libs=("$base"/llama/tools/server/{libllama-server-impl.a,libserver-context.a}
      "$base"/llama/common/{libllama-common.a,libllama-common-base.a}
      "$base"/llama/tools/mtmd/libmtmd.a "$base"/llama/src/libllama.a
      "$base"/llama/ggml/src/{libggml.a,libggml-cpu.a,libggml-base.a}
      "$base"/llama/vendor/hash/libvendor-hash.a "$base"/ui/apps/chat/libllama-ui.a
      "$base"/llama/vendor/cpp-httplib/libcpp-httplib.a)
sha256sum "$d"/{build.sh,verify.cpp} "$obj" "${libs[@]}" "$base"/bin/{llama-server,check-desktop-logits} \
    src/desktop/{rows.h,raw_tasks.inc,slot_proof.hpp,CMakeLists.txt,matrix.cpp,dispatch.cpp,suffix.cpp,prefix_blocks.cmake,prefix_blocks.hpp} \
    scripts/{local.py,fetch_desktop.py,weight_cache.py} >"$out/inputs.sha256"
g++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Isrc/desktop -I.deps/llama.cpp/include \
    -I.deps/llama.cpp/ggml/include -c "$d/verify.cpp" -o "$out/verify.o"
g++ -O3 -DNDEBUG "$obj" "$out/verify.o" -Wl,--wrap=llmcpu_mx_strip \
    -Wl,--wrap=llama_batch_ext_add_token "${libs[@]}" -pthread -ldl -lm -o "$out/llama-server"
sha256sum -c "$out/inputs.sha256"
nm -g --defined-only "$out/llama-server" >"$out/defined.txt"
for name in llmcpu_mx_strip llama_batch_ext_add_token; do
    grep -E " T (__wrap_)?$name$" "$out/defined.txt"
    grep -q " T __wrap_$name$" "$out/defined.txt"
    grep -q " T $name$" "$out/defined.txt"
done
sha256sum "$out"/{verify.o,llama-server} >"$out/outputs.sha256"
sha256sum -c "$out/outputs.sha256"
"$out/llama-server" --version
python3 -BS "$d/bind.py" "$out"
