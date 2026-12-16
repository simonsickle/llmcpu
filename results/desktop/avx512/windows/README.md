# Compiling the CPU experiments for Windows x64

The [Linux cross-compiler run](wincompile.log) produced **eight x86-64 Windows COFF objects**. The attention object contained the AVX-512 instruction `vcvtph2ps` with a ZMM destination. This checks compilation with Zig 0.15.2 and Clang 20.1.2. No Windows executable was linked or run. The experiment gives no Windows throughput estimate.

| Candidate and exact diff | Translation units compiled |
|---|---|
| [Batching and prompt reuse](../../batching/rebuild83/source/release.patch.gz) | `slot_windows.cpp`, `prefix_blocks.cpp`, `desktop-context.cpp`, `desktop-server.cpp` |
| [One to four attention workers](../../kv-wide/spread/release.patch.gz) | `desktop-ops.cpp`, `kquants.cpp` |
| [Early JSON column proposal](../../document-alignment/columns/replay/release.patch.gz) | `suffix.cpp`, `kquants.cpp` |

These are three independent edits. Each candidate supplied its own include directory, so the two builds of `kquants.cpp` exercised different tests. The batch launcher's final chat handling changed Python files only. The CMake stage used the same native files before and after that edit.

The [original driver](windows.py) called the compiler with `-target x86_64-windows-gnu`, C++17 and `-O1`. The target in the version banner describes the compiler host. For each successful compilation the driver checked the AMD64 machine field before logging the object size and SHA-256. For attention it also checked the disassembly with GNU objdump. The transcript contains the input and object digests. The temporary objects have not been included.

## Check the recorded inputs

Run from the llmcpu root with Python 3.11 or newer. The [verifier](verify.py) checks the three decompressed patches, exact driver, transcript and expected source order. The second command also uses the original SHA-256 Git history. It applies the edits to disposable indices and checks every resulting Git tree and the directly compiled source files. Neither check loads a model or runs a compiler.

~~~bash
d="$PWD/results/desktop/avx512/windows"
python3 -BS "$d/verify.py"
python3 -BS "$d/verify.py" --history
~~~

## Repeat the compilation

Use Linux x86-64, Git with SHA-256 support, CMake 3.24+, Ninja, a C++ compiler, GNU objdump with PE support, Python with venv, and writable `/dev/shm`. The following commands use one fresh directory and download the pinned tools and upstream source. Use a path without spaces for the scratch directory. Keep Python assertions enabled.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/avx512/windows"
scratch=$(mktemp -d)
work="$scratch/tree"
python3 -BS "$d/verify.py" --prepare "$work"
python3 -m venv "$scratch/env"
py="$scratch/env/bin/python"
"$py" -m pip install ziglang==0.15.2
cd "$work"
mkdir .deps
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git .deps/llama.cpp
test "$(git -C .deps/llama.cpp rev-parse HEAD)" = 88405c1afe4557e6e90e078650d94d61a3a568aa
stage=local-runs/index-check/raw17
cmake -S "$stage/src/desktop" -B "$stage/build/stage" -G Ninja \
    -DLLAMA="$PWD/.deps/llama.cpp" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DLLAMA_BUILD_UI=OFF
"$py" -B "$d/windows.py" bundle83 kvspread80 column80 > "$scratch/fresh.log"
"$py" -BS "$d/verify.py" --work "$work" --replay "$scratch/fresh.log"
~~~

The replay compares the three generated translation units after normalizing their embedded absolute source paths to the original checkout location. It checks the fresh compiler input hashes against the actual paths and requires all eight success records. Compiler paths and COFF timestamps can change the object hashes.
