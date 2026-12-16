#!/usr/bin/env bash
# Build the same pinned, CPU-only desktop runtime on Linux x86-64.
set -euo pipefail
cd "$(dirname "$0")/.."

offline=0
probe=0
trap_build=OFF
profile=0
for arg in "$@"; do
    case "$arg" in
        --offline) offline=1 ;;
        --check-cpu) probe=1 ;;
        --test-avx2) trap_build=ON ;;
        --with-profile) profile=1 ;;
        --help|-h)
            echo "Usage: [JOBS=4] scripts/build_desktop.sh [--offline] [--check-cpu] [--test-avx2 | --with-profile]"
            echo "  --check-cpu  Report supported instructions and exit before setup"
            echo "  --offline    Use the existing dependency checkout and build tools"
            echo "  --test-avx2  Build the isolated fallback server and run its kernel tests"
            echo "  --with-profile  Also build the instrumented server for profile_desktop.py"
            exit 0 ;;
        *) echo "Unknown argument $arg. See --help." >&2; exit 2 ;;
    esac
done
if [[ $trap_build == ON && $profile == 1 ]]; then
    echo "--test-avx2 uses a separate build tree. Run --with-profile in a separate invocation." >&2
    exit 2
fi
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo "This build script targets Linux x86-64." >&2
    exit 1
fi
mkdir -p build
"${CXX:-c++}" -O2 -std=c++17 -march=x86-64 -mno-avx src/desktop/check_cpu.cpp -o build/check-cpu
build/check-cpu
if (( probe )); then exit 0; fi

if [[ -x .venv/bin/python ]]; then export PATH="$PWD/.venv/bin:$PATH"; fi
python3 -c 'import sys
if sys.version_info < (3, 11):
    sys.exit("Use Python 3.11 or newer.")'
jobs=${JOBS:-$(PYTHONPATH=scripts python3 -c 'import cpu_cache; print(cpu_cache.linux_worker_limit(8))')}
if [[ ! $jobs =~ ^[1-9][0-9]*$ ]]; then
    echo "Set JOBS to a positive integer." >&2
    exit 2
fi

if ! command -v ninja >/dev/null || ! python3 -c '
import re, shutil, subprocess, sys
if not shutil.which("cmake"):
    sys.exit(1)
version = subprocess.check_output(["cmake", "--version"], text=True)
match = re.search(r"cmake version (\d+)\.(\d+)", version)
sys.exit(0 if match and tuple(map(int, match.groups())) >= (3, 24) else 1)'; then
    if (( offline )); then
        echo "Install CMake 3.24+ and Ninja or run once without --offline." >&2
        exit 1
    fi
    if [[ ! -x .venv/bin/python ]]; then python3 -m venv .venv; fi
    .venv/bin/python -m pip install --disable-pip-version-check cmake==4.5.1 ninja==1.13.2
    export PATH="$PWD/.venv/bin:$PATH"
fi

if [[ ! -f .deps/llama.cpp/CMakeLists.txt ]]; then
    if (( offline )); then
        echo "Missing .deps/llama.cpp. Run once without --offline." >&2
        exit 1
    fi
    mkdir -p .deps
    git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git .deps/llama.cpp
fi
# CMake verifies the checkout's full commit ID before adding its targets.
dir=build/linux
if [[ -x build/desktop/bin/llama-server ]]; then dir=build/desktop; fi
targets=(check-kquants check-desktop-logits pack-palette fit-screen llama-server llama-bench)
if [[ $trap_build == ON ]]; then
    dir=build/desktop-avx2
    targets=(check-kquants check-desktop-logits llama-server)
fi
configure_desktop() {
    cmake -S src/desktop -B "$dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DLLMCPU_TEST_AVX2_ONLY="$trap_build" -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE="$1"
}
# Both servers can share the pinned build tree. Only the CPU graph
# translation unit and dependent links change between the two modes.
if (( profile )); then
    configure_desktop ON
    cmake --build "$dir" --parallel "$jobs" --target llama-server
fi
configure_desktop OFF
cmake --build "$dir" --parallel "$jobs" --target "${targets[@]}"

# Verify the actual instruction encodings. Even a 256-bit operation
# can require AVX-512VL if assembled with an EVEX prefix.
check_desktop_object() {
    local object suffix="${2:-S}"
    object=$(find "$dir" -name "$1.$suffix.o" -print -quit)
    if [[ -z "$object" ]]; then
        echo "Missing object for $1.$suffix" >&2
        return 1
    fi
    LC_ALL=C objdump -d -w -Mintel "$object" | awk -F '\t' -v name="$1" '
        /^[[:space:]]*[0-9a-f]+:/ {
            instructions++
            if ($2 ~ /^62 /) evex++
            # Binutils may write "{vex}" before a dot mnemonic.
            if ($3 ~ /(^|[[:space:]])vpdp/) { dots++; if ($2 !~ /^62 /) vex++ }
            if ($3 ~ /(^|[[:space:]])vpdpbusd.*zmm/) wide++
            if ($3 ~ /^ud2/) traps++
        }
        END {
            if (name=="kquants" && !evex && vex) exit 0
            if (name=="kquants_vl" && wide && !vex) exit 0
            if (name=="avx2-only" && !evex && !dots && traps) exit 0
            if (name=="desktop-ops" && instructions && !evex && !dots) exit 0
            print "Unexpected SIMD encoding in " name > "/dev/stderr"
            exit 1
        }'
}
if command -v objdump >/dev/null && objdump --version | grep -F "GNU objdump" >/dev/null; then
    if [[ $trap_build == ON ]]; then
        check_desktop_object avx2-only
        check_desktop_object desktop-ops cpp
    else
        check_desktop_object kquants
        check_desktop_object kquants_vl
    fi
else
    echo "Skipping static instruction checks. Install GNU binutils to enable them." >&2
fi
LLMCPU_STOCK=0 "$dir/bin/check-kquants"
LLMCPU_STOCK=1 "$dir/bin/check-kquants" --stock
"$dir/bin/check-kquants" --features
