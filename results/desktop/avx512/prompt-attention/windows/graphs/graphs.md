# Windows functions inside a Linux attention graph

[Build identities](build.json) · [Original JSON and log](native.json.gz) · [Integration driver](../probe/integration.py) · [Direct comparison](../probe/README.md)

The direct check covers each individual entry point. The integration driver additionally tests dispatch, argument passing from the generated operator, masking, rescaling and the final result of each CPU graph.

For each Linux build, the driver replays the original Ninja server link with unchanged inputs and requires a byte-identical control executable. Each comparison keeps the original compiler options. The only extra definitions in the Windows-function caller select the two external APIs and the Microsoft x64 calling convention. The three candidate links replace the generated attention object in a private copy of the matching CPU archive.

| Linux caller | EVEX sites in operator | External functions | Graph pairs | Matched FP32 values per path |
| --- | ---: | ---: | ---: | ---: |
| Regular GCC | 739 | 0 | 63 | 10,971,136 |
| GCC with Windows functions | 0 | 8 | 63 | 10,971,136 |
| Restricted GCC | 0 | 0 | 63 | 10,971,136 |

The external archive uses distinct member names for the two code objects. For each one the driver checks the bytes against its original Windows file, verifies the member after insertion and checks the final machine code and entry points in the Linux server. It requires a non-executable GNU stack for all links.

The [graph checks](../../mask/guard.py) compare the entire FP32 output buffer and the physical input bytes for every case. Each variant uses its corresponding unmodified control. The external caller also matched regular GCC on every input and output digest. The regular and external operators each used wide products on 25 graphs, key transposition on 21 and the uniform-mask shortcut on nine. The restricted operator used none of them. This prompt test exercises the four new entry points. The four decode entries have [separate numerical checks](../../../windows-paired/README.md).

The Microsoft x64 functions ran inside Linux processes on an AMD EPYC 9V74. This result covers numerical agreement and dispatch. Native Windows execution and timing remain unmeasured.

## Verify offline

Run the checker from the project root with Python 3.11 or newer. It validates both prior links and the archive, checks all instruction and dispatch records and compares each graph with the [previous row-bound version](../../mask/rows/README.md). No model, local server or compiler is needed.

~~~bash
g=results/desktop/avx512/prompt-attention/windows/graphs
python3 -BS "$g/check.py"
(cd "$g" && sha256sum -c SHA256SUMS)
~~~

## Repeat

Start in the project root on Linux with the pinned llama.cpp dependency, GCC, CMake, Ninja, GNU binutils, Python 3.11 or newer, Zig 0.15.2 and the CPU features listed in the [direct comparison](../probe/README.md). Use the following variables in the same shell.

- `old` is the [clean four-query parent export](../../../../kv-wide/four/rebuild/README.md#repeat-the-two-builds) with both complete builds in `build/linux` and `build/desktop-avx2`.
- `s` is the candidate source export containing the Windows prompt headers and CMake changes. It needs access to the pinned `.deps` folder.
- `d` is the [probe directory](../probe/).
- `work` is an existing temporary directory on an executable filesystem. The example expects the direct comparison to have produced `$work/direct/external.obj` and `$work/direct/external.o`.

~~~bash
set -euo pipefail
kv="$PWD/results/desktop/avx512/windows-paired"
bash "$kv/leaf.sh" "$s" "$kv/probe" "$work/kv"
for build in linux desktop-avx2; do
    flag=OFF
    if [[ "$build" == desktop-avx2 ]]; then flag=ON; fi
    cmake -S "$s/src/desktop" -B "$s/build/$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DLLMCPU_TEST_AVX2_ONLY="$flag" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
done
python3 -BuS "$d/integration.py" "$old" "$s" "$work/kv/external.o" "$work/direct/external.o" "$work/ops"
~~~

The output directory must be fresh. The driver leaves `report.json` and the control binaries there. Each of `normal`, `external` and `restricted` contains the linked server in `bin/llama-server`, its libraries, `link.json` and `guard/proof.json`. Further server measurements can reuse these binaries without changing the parent or the candidate source export.
