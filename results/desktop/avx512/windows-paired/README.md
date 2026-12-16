# Windows x64 paired AVX-512 attention

[Six-file change](release.patch.gz) · [Build record](build.json) · [Compiler and guard logs](native.json.gz) · [Linux reference](../../kv-wide/long/README.md)

The Windows desktop build uses MSVC for C++ and Zig for assembly. The earlier paired attention kernels needed GCC or Clang function attributes. This change moves the four wide loops into a separate x64 object for Windows. Linux still includes the same arithmetic in the operator. The default stays off. All selection happens in the ordinary CPU operator before any call into the wide object.

The caller and the separate object share a 40-byte step format. No vector types cross the interface. The kernel preserves the four eight-lane dot products, reduction order and rounding between rescaling and accumulation. The first version allowed the external functions even if ggml itself used a wider reduction. The [compiler check](baseline.py) reproduced that problem with `-mavx512f`. The revised caller requires AVX2, F16C and FMA without a global AVX-512F target. It emitted no calls for any of the four incompatible compiler settings or the restricted build.

## What ran

- CMake generated two Windows Ninja build graphs. Only the ordinary build included the separate object. Zig 0.15.2 compiled it for `x86_64-windows-msvc`. Both the standalone command and CMake produced the same four entry offsets and the same 1,945 bytes of instructions. The code had no relocations. The only undefined symbol was an unreferenced `_fltused` marker.
- A separate Clang Windows GNU cross-compile used the generated operator and its CMake definitions. The ordinary operator had four external references, the restricted operator zero. Neither operator contained EVEX instructions. The wide instructions are confined to the separate object for this path.
- On an AMD EPYC 9V74 running Linux, [the scalar probe](probe/probe.cpp) exercised the actual Windows instructions with the x64 Microsoft calling convention. It matched 351,360 FP32 values across 1,152 cases, plus surrounding guards. The test copied just the relocation-free code to an ELF object. [The object reader](probe/objects.py) checked the instruction bytes and entry points before execution. The original Windows object keeps its unwind information.
- Three Linux builds of the generated operator ran against the b13171 reference. A [driver](dispatch.py) replaced one member in copies of the earlier CPU archives. The external variant also linked the verified machine code. All 60 process transcripts matched the [earlier controls](../../kv-wide/long/guard.sh). Each process compares every FP32 worker partial and guard before reduction.
- The [server link](relink.py) reproduced both prior binaries exactly and then replaced only the CPU archive. The external variant also made the stack explicitly non-executable. The new binaries are **Linux** executables. These checks do not measure MSVC compilation, Windows loading, exception handling or Windows speed.

| Linux caller | Wide instructions in caller unit | External functions | Matched worker chunks |
| --- | ---: | ---: | ---: |
| GCC with Windows functions | 0 | 4 | 1,650 |
| Normal GCC | 268 EVEX | 0 | 1,650 |
| Restricted GCC | 0 | 0 | 1,650 |

## Verify the archived evidence

From the repository root, use Python 3.11 or newer with GNU patch. No model or executable is required. The checker replays the source patch, compares the dispatch logs to the prior verified build and verifies the two control and two candidate link records.

~~~bash
d=results/desktop/avx512/windows-paired
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/check.py"
~~~

## Reproduce on Linux

Use a full SHA-256 clone, the [Linux dependencies](../../../../DESKTOP.md#linux-x86-64), the pinned llama.cpp source in `.deps/llama.cpp`, [Zig 0.15.2](../prefetch/README.md#repeat-on-linux), GNU binutils and AVX-512 VNNI. Choose an executable temporary filesystem. The leaf probe requires AVX-512F/BW/DQ/VL, F16C and FMA. It calls the functions directly after checking those CPU features.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/avx512/windows-paired"
old="$PWD/results/desktop/kv-wide/long"
work=$(mktemp -d)
bash "$old/../hint/integrated/rebuild.sh" "$work/base"
prior="$work/base/src"
gzip -dc "$old/release.patch.gz" | patch -d "$prior" -p1 -F0 --batch --forward -s
python3 -BS "$old/archive.py" --source "$prior"
s="$work/src"
cp -a "$prior" "$s"
gzip -dc "$d/release.patch.gz" | patch -d "$s" -p1 -F0 --batch --forward -s
python3 -BS "$d/check.py" --source "$s"
bash "$d/leaf.sh" "$s" "$d/probe" "$work/direct"
for mode in OFF ON; do
    bash "$d/cross.sh" "$work/$mode" "$s" "$mode"
    python3 -B "$d/consumer.py" "$s" "$work/$mode" "$mode"
done
python3 -B "$d/baseline.py" "$work/OFF"
python3 -BS "$d/probe/objects.py" "$work/OFF/kv512_external.obj" "$work/direct/external.o"
~~~

To repeat the complete operator controls, continue in the same shell. The prior libraries stay unchanged. Build paths and compiler versions can change binary hashes.

~~~bash
for mode in linux desktop-avx2; do
    restricted=OFF
    if [[ "$mode" == desktop-avx2 ]]; then restricted=ON; fi
    cmake -S "$prior/src/desktop" -B "$prior/build/$mode" -G Ninja \
        -DLLAMA="$PWD/.deps/llama.cpp" -DCMAKE_BUILD_TYPE=Release -DLLMCPU_TEST_AVX2_ONLY="$restricted"
    cmake --build "$prior/build/$mode" --target check-kquants --parallel 1
done
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA="$PWD/.deps/llama.cpp" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
bash "$d/run-dispatch.sh" "$s" "$prior" "$s/build/linux" "$work/direct/external.o" "$work/callers"
~~~

To reproduce the server links, follow the [original link procedure](../../kv-wide/long/README.md) with `"$prior/build/linux"` as the long build. Run the following command after recreating both original binaries.

~~~bash
python3 -BS "$d/relink.py" "$work/original/src/build/linux" "$prior/build/linux" "$work/callers" "$work/servers"
~~~

## Native Windows check

After applying the patch and [building on Windows](../../../../DESKTOP.md#windows-setup), use a fresh PowerShell session on a compatible AVX-512 VNNI system. The output should report 50 of 180 paired chunks, 100 of 270 long chunks and 10 of 15 for each stride case using AVX-512. A restricted build should select zero.

~~~powershell
$env:LLMCPU_STOCK = "0"
$env:LLMCPU_TRACE = "1"
$env:LLMCPU_AVX512 = "512"
$env:LLMCPU_KV512 = "1"
$env:LLMCPU_KV512_PREFETCH = "1"
$env:LLMCPU_KV512_LONG = "1"
.\build\desktop\bin\check-kquants.exe
~~~
