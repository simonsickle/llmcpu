#!/usr/bin/env bash
# Configure a Windows-targeted Ninja tree to check the custom object graph from Linux.
set -euo pipefail
d=$1
src=$2
mode=$3
test ! -e "$d"
mkdir -p "$d"
zig=$(python3 -Bc 'import pathlib,ziglang;print(pathlib.Path(ziglang.__file__).with_name("zig"))')
for modecc in cc c++;do
  printf '#!/usr/bin/env bash\nexec "%s" %s -target x86_64-windows-gnu "$@"\n' "$zig" "$modecc" >"$d/$modecc"
  chmod 700 "$d/$modecc"
done
cmake -G Ninja -S "$src/src/desktop" -B "$d" -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_SYSTEM_PROCESSOR=AMD64 \
  -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY -DCMAKE_AR=/usr/bin/ar -DCMAKE_RANLIB=/usr/bin/ranlib \
  -DCMAKE_C_COMPILER="$d/cc" -DCMAKE_CXX_COMPILER="$d/c++" -DCMAKE_RC_COMPILER="$zig" -DZIG="$zig" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DLLMCPU_TEST_AVX2_ONLY="$mode" \
  -DLLAMA="$PWD/.deps/llama.cpp"
if [[ "$mode" == OFF ]];then
   ninja -C "$d" -j1 kv512_external.obj
   sha256sum "$d/kv512_external.obj"
fi
