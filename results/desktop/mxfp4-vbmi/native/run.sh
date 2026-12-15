#!/usr/bin/env bash
# Run from a patched desktop build with static GGML archives.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: bash native/run.sh SOURCE_ROOT BUILD_ROOT NEW_DIRECTORY" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "$1" && pwd)
build=$(cd "$2" && pwd)
python3 -BS "$here/verify.py" --candidate "$src"
mkdir "$3"
out=$(cd "$3" && pwd)
lib=$build/llama/ggml/src
ggml=$src/.deps/llama.cpp/ggml
flags=(-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wno-unused-function -march=x86-64-v3
       "-I$src/src/desktop" "-I$ggml/include" "-I$ggml/src" "-I$ggml/src/ggml-cpu")
libs=(-Wl,--start-group "$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a" -Wl,--end-group -ldl -lm -pthread)
exe=$build/bin/check-kquants
env -i PATH="$PATH" "$exe" > "$out/stock.log" 2>&1
common=(env -i PATH="$PATH" LLMCPU_STOCK=0 LLMCPU_TRACE=1 LLMCPU_MX_VBMI=1)
"${common[@]}" "$exe" > "$out/opt.log" 2>&1
"${common[@]}" LLMCPU_AVX512=0 LLMCPU_VNNI=0 "$exe" > "$out/avx2.log" 2>&1
g++ "${flags[@]}" "$here/guard.cpp" "${libs[@]}" -o "$out/guard"
(cd "$out" && sha256sum guard > guard.sha256)
mkdir "$out/checks"
guard_case() {
    local name=$1 expected=$2
    shift 2
    taskset -c "${GUARD_CPU:-2}" env -i PATH="$PATH" LLMCPU_TRACE=1 LLMCPU_STOCK=0 "$@" \
        "$out/guard" "$expected" > "$out/checks/$name.log" 2>&1
    grep '^PASS vbmi=' "$out/checks/$name.log"
}
guard_case prior off
guard_case zero off LLMCPU_MX_VBMI=0
guard_case malformed off LLMCPU_MX_VBMI=01
guard_case stock off LLMCPU_MX_VBMI=1 LLMCPU_STOCK=1
guard_case width off LLMCPU_MX_VBMI=1 LLMCPU_AVX512=256
guard_case novnni off LLMCPU_MX_VBMI=1 LLMCPU_VNNI=0
guard_case nomx off LLMCPU_MX_VBMI=1 LLMCPU_NO_MXFP4=1
guard_case nopairs off LLMCPU_MX_VBMI=1 LLMCPU_NO_PAIRS=1
guard_case vbmi on LLMCPU_MX_VBMI=1
python3 -BuS "$here/bridge.py" "$src" "$build" "$out/abi" > "$out/abi.log" 2>&1
if [[ -n "${ZIG_PYTHON:-}" ]]; then
    "$ZIG_PYTHON" -Bu "$here/cross.py" "$src" "$build" "$out/windows" > "$out/cross.log"
fi
if [[ -n "${QEMU_X86_64:-}" ]]; then
    emulation=(taskset -c "${EMULATOR_CPU:-1}" "${common[@]}" "$QEMU_X86_64" -cpu Haswell,-hle,-rtm)
    "${emulation[@]}" "$exe" --q40-prompt256 > "$out/haswell.log" 2>&1
    "${emulation[@]}" "$out/guard" off > "$out/haswell-mx.log" 2>&1
    "${emulation[@]}" "$out/guard" off > "$out/haswell-mx2.log" 2>&1
fi
(cd "$out" && sha256sum -c guard.sha256)
python3 -BS "$here/records.py" "$out" "$out/evidence"
if [[ -n "${ZIG_PYTHON:-}" ]]; then
    cp "$out/windows/coff.json" "$out/evidence/coff.json"
fi
python3 -BS "$here/verify.py" --fresh "$out/evidence"
