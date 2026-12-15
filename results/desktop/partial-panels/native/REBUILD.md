# Reproduce the native panel checks

The recorded build used Linux x86-64, GNU C++ 14.2, CMake Release, Ninja and llama.cpp b13171 at `88405c1afe4557e6e90e078650d94d61a3a568aa`. It used the desktop CPU configuration with static GGML libraries, AVX2 baseline code and separately dispatched AVX-512 VNNI assembly. Use an AVX-512 VNNI machine to exercise the enabled cases. The forced AVX2 case runs on that same CPU.

You need Git, gzip, Python 3, CMake 3.24 or newer, Ninja, GCC/G++, a GNU-compatible linker, taskset and sha256sum. The build needs the [desktop prerequisites](../../../../DESKTOP.md). No GGUF is required for these checks.

## Recover the tested files

Start in a repository containing this results directory. The commands use a fresh temporary source export. If your clone uses different Git object IDs, supply an equivalent clean source export and use `verify.py --before` to check the eight touched files. A source tree containing the patch already can be checked with `--after` and built directly.

```bash
set -euo pipefail
study="$PWD/results/desktop/partial-panels"
parent=$(cat "$study/native/receipts/base.txt")
work=$(mktemp -d)
git archive "$parent" src tests scripts | tar -x -C "$work"
cd "$work"
python3 -BS "$study/verify.py" --before .
gzip -dc "$study/release.patch.gz" > paired.patch
git apply --check paired.patch
git apply paired.patch
python3 -BS "$study/verify.py" --after .
```

The staged patch is 28,901 bytes after decompression, with SHA-256 `5ed52abc5173e2c8df6bcfb4a860d5d740a9fcdb5d13ae0f1c2881d00dc43664`. The [author patch](receipts/author.patch.gz) has different Git headers and hunk context around a blank line. Both patches reproduce the same eight file hashes. Apply only the staged patch. Each source check replays both forms in memory, verifies the exact hunk positions and checks the opposite image of every file.

## Build and replay

Continue in the patched export. Substitute a logical CPU allowed by your machine for the recorded CPU 1. The dependency checkout can be reused if it is clean and at the pinned revision.

```bash
git clone --branch b13171 --depth 1 https://github.com/ggml-org/llama.cpp.git .deps/llama.cpp
cmake -S src/desktop -B build/partial -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/partial --target llama-server check-desktop-logits check-kquants --parallel 3
CHECK_CPU=1 bash "$study/native/replay.sh" build/partial build/partial-checks
python3 -BS "$study/verify.py" --run build/partial-checks
```

The [portable driver](replay.sh) expects a new output directory. It runs all four Q4_0 settings through `check-kquants --q40-prompt256`, enables Q8_0 for the complete suite and repeats the complete suite with both experimental controls requested and AVX-512 and VNNI disabled. It then compiles and runs the [Q4_0 cases](q4-guard.sh) and [Q8_0 cases](check.sh) against the new static libraries. Each environment setting starts a separate process. The Q8_0 [build helper](build.sh) receives the final argument `guard` to select only the direct test. The other branch belongs to the separate model profiler.

The replay records local executable hashes and compares kernel results, counts and dispatch markers. The original [binary hashes](receipts/binaries.sha256) identify the measured executables. Build paths and toolchain differences can change those hashes. The [probe hashes](receipts/probes.sha256) also identify two independently built model profilers, which the direct replay does not use.

## How the recorded run was staged

The [build log](receipts/build-session.txt) and [compiler log](receipts/compile.txt.gz) refer to a reused native build directory. The runner checked the staged source export, [removed stale inputs](receipts/park.txt), [synchronized the changed paths](receipts/sync.txt) and verified all eight candidate source hashes before compiling. The names paired59 and raw17 identify the recorded export and reusable build directory, respectively. The clean build above avoids that workspace dependency.

The [guard session](receipts/guard-session.txt) records the command sequence and executable checks. The archive preserves both complete check-kquants logs as timestamp-free gzip files. The per-process Q8_0 logs are stored as exact text with individual SHA-256 digests in [q8-cases.json](logs/q8-cases.json). The archived [test receipt](receipts/python.txt) reports 349 Python tests with four skips.
