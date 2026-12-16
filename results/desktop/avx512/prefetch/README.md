# Checking AVX-512 prefetch code generation for Windows

The [Linux cross-compiler](windows.py) produced four Windows x64 COFF objects from the [server experiment](../../kv-wide/hint/README.md). It compiled the generated attention source and the kernel tests with and without the explicit `LLMCPU_TEST_AVX2_ONLY` definition. The [transcript](windows.log) includes all four input and object digests. No Windows executable was linked or run.

| Score or value loop | FP16 conversions into ZMM | ZMM FMA | T0 prefetch |
| --- | ---: | ---: | ---: |
| Scores, original | 8 | 16 | 0 |
| Scores, prefetch | 8 | 16 | 4 |
| Values, original | 8 | 16 | 0 |
| Values, prefetch | 8 | 16 | 4 |

These are static instruction counts from Clang 20.1.2 in Zig 0.15.2 with `-O1`. The restricted operator object contained none of the four paired AVX-512 specializations. This experiment passes the definition directly on the cross-compiler command line. It checks those translation units independently of the build system's runtime CPU selection.

A [second cross-compilation](rebuild.log) started with a fresh source export and applied the published changes. Its instruction counts matched the first run. The two builds used different absolute include paths and produced different object hashes.

## Verify

From the repository root, use Python 3.11 or newer. This command checks the original transcript, compiler script and [native source digests](../../kv-wide/hint/after.sha256).

~~~bash
d=results/desktop/avx512/prefetch
python3 -BS "$d/verify.py"
~~~

## Repeat on Linux

Use a Linux x86-64 host with writable `/dev/shm`, GNU objdump with COFF support, Python with venv, Git, Ninja, GCC and CMake 3.24 or newer. Start with the pinned b13171 checkout in `.deps/llama.cpp`. This uses the [original native source](../../kv-wide/hint/README.md) and asks CMake for the two compilation recipes. It does not build the Linux server.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/avx512/prefetch"
native="$PWD/results/desktop/kv-wide/hint"
work=$(mktemp -d)
src="$work/source"
build="$work/build"
mkdir "$src"
python3 -BS "$native/archive.py" --extract "$work/records"
git archive 7e42badc378ba05b8f6945462c9076e14f4addf551d8827c96bdf1873d0e98cd | tar -x -C "$src"
(cd "$src" && git apply "$work/records/base-to-hinted.patch")
python3 -BS "$native/archive.py" --source "$src"
cmake -S "$src/src/desktop" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA="$PWD/.deps/llama.cpp" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
python3 -m venv "$work/env"
"$work/env/bin/python" -m pip install ziglang==0.15.2
"$work/env/bin/python" "$d/windows.py" --repo "$src" --stage "$src" --build "$build" > "$work/windows.log"
python3 -BS "$d/verify.py" --compare "$work/windows.log"
~~~

Absolute include paths in the generated source can change the digests across builds. The verifier requires the native files to match and checks that both variants in each run use the same inputs. It checks which loops use prefetch independently of the exact instruction counts.
