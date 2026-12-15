#!/usr/bin/env bash
# Build the same pinned, CPU-only desktop runtime on Linux x86-64.
set -euo pipefail
cd "$(dirname "$0")/.."

offline=0
probe=0
trap_build=OFF
for arg in "$@"; do
    case "$arg" in
        --offline) offline=1 ;;
        --check-cpu) probe=1 ;;
        --test-avx2) trap_build=ON ;;
        --help|-h)
            echo "Usage: [JOBS=4] scripts/build_desktop.sh [--offline] [--check-cpu] [--test-avx2]"
            echo "  --check-cpu  Report supported instructions and exit before setup"
            echo "  --offline    Use the existing dependency checkout and build tools"
            echo "  --test-avx2  Build and run only the isolated fallback kernel tests"
            exit 0 ;;
        *) echo "Unknown argument $arg. See --help." >&2; exit 2 ;;
    esac
done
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
    targets=(check-kquants)
fi
cmake -S src/desktop -B "$dir" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLMCPU_TEST_AVX2_ONLY="$trap_build"
cmake --build "$dir" --parallel "$jobs" --target "${targets[@]}"
LLMCPU_STOCK=0 "$dir/bin/check-kquants"
LLMCPU_STOCK=1 "$dir/bin/check-kquants" --stock
"$dir/bin/check-kquants" --features
