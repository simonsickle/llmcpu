# Win64 calling convention for packed MXFP4 experts

**The corrected Linux bridge entered all three Win64 assembly wrappers and matched 309,760 FP32 reference values bit for bit.** The first probe matched the same values while entering just one wrapper. We rejected that coverage result and kept both runs.

| Probe | Assembly wrappers entered | Mapped values matched | Deliberate XMM6 clobber | Decision |
|---|---:|---:|---|---|
| [Original](evidence/v1-positive.txt) | 1 of 3 | 309,760 | [Detected](evidence/v1-negative.txt) | Reject |
| [Corrected](evidence/v2-positive.txt) | 3 of 3 | 309,760 | [Detected](evidence/v2-negative.txt) | Accept for the bridge |

This is a calling-convention and numerical check on Linux x86-64. It provides no Windows speed measurement. Windows loading, exception handling and a native Windows model run remain untested.

A [fresh replay](evidence/replay.json) with the GGML archives from the [combined Linux build](../../repacked-q4/rebuild/README.md) also executed the Zig-generated Windows machine code. Both the direct COFF and GCC bridges reproduced the failed one-wrapper control and the corrected three-wrapper pass. We verified the 5,984-byte linked image before calling it.

## Why the original probe missed two kernels

The original [test translation unit](src/legacy/check.cpp) used `#include "mx_mapped.inc"` under `PRIVATE_KERNEL`. GCC searched beside the test first and found an [earlier implementation](src/legacy/mx_mapped.inc). That implementation processed every input separately with the dual-stream kernel. Its results could match all 16 column counts without calling either multi-input entry point.

The [corrected source](src/guard.cpp) changes only the include to `#include <mx_mapped.inc>`. The first include directory supplies the [intended dispatcher](src/windows/mx_mapped.inc). The revised probe checks the compiler dependency list and the undefined assembly references before linking. A replay places the old file beside both callers to reproduce the original hazard. Three symbols in a linked binary alone would give insufficient evidence, since every adapter is linked in both builds. The [coverage counters](src/adapter.s) record actual entry.

The [saved record](evidence/record.json) includes the identities of the two files selected in the dependency check, the references from the corrected object and the symbol references extracted from the four original executables. The original include search was repeated during diagnosis. The disassembly of the first bridge independently shows calls only to `llmcpu_mx_mapped_dual`.

## Which results are affected

| Experiment | Impact and evidence |
|---|---|
| Standalone Linux multi-input development check | Its `PRIVATE_KERNEL` build has the same problem as the original bridge. Its 309,760 comparisons establish only the single-input path. The saved caller references only the dual-stream kernel. |
| [Published Linux graph and guard checks](../graphs/README.md) | The [runner](../graphs/run.sh) compiles the guard without `PRIVATE_KERNEL` and links the CMake archives. The [integrated patch](../graphs/candidate.patch) puts the intended include beside the dispatcher. The archived Linux guard executable references all three kernels. Its [log](../graphs/graph.log) also records 2,004,480 matching graph values. |
| [GPT-OSS 20B model study](../README.md) | The full and step score checks, both timing reports and both generated-history replays identify the same integrated checker and server as the [graph build](../graphs/build.json). The standalone guard supplied neither executable. The two [rejected diagnostics](../protocol.md) retain their original protocol-specific reasons. |
| [One- and two-stream synthetic trials](../../mxfp4-experts/README.md) | Both callers include their own `candidate.hpp` and use the `oss47_mapped8` entry point. The [build script](../../mxfp4-experts/run.sh) and both source manifests bypass the private include. |
| [Earlier mapped and repacked benchmarks](../../mxfp4.md) | The ordinary desktop kernels and queue measurements predate the private bridge. The linked follow-up studies are covered above. |

The [impact inventory](evidence/impact.json) pins the six model reports, graph build, source files and independent expert trials. The offline verifier checks these identities against the surrounding studies when given `--desktop`. The recorded call sites distinguish caller references from runtime coverage. The original executables and model are unnecessary for the offline audit.

## What the bridge checks

The [assembly](src/windows/mx_mapped_512.S) accepts four Win64 register arguments and a fifth stack argument. The saved nonvolatile state comprises RSI, RDI and the lower halves of XMM6 through XMM15. Each routine reserves 168 stack bytes after its two pushes. The [driver](src/driver.c) and adapter check the eight nonvolatile integer registers, all ten nonvolatile vector registers and MXCSR control bits. The deliberate negative test must identify XMM6 and exit with status 90.

The numerical guard compares 1–16 input columns with the actual b13171 mapped x86 row dot. It covers all 256 E8M0 values, all four flush-to-zero and denormals-are-zero settings, odd tile counts, protected boundaries, misaligned weights, signed −128 activation codes and nonfinite half scales. The fallback marker is expected for those deliberately exceptional inputs.

The first probe compiled a Windows x86-64 COFF object with Zig 0.15.2 and reassembled the Windows branches as ELF with GCC on Linux. The second probe reused and rechecked that COFF object, verified the preprocessed assembly was unchanged and rebuilt the Linux bridge. Both GCC bridges drop the PE unwind directives and use ELF section names. The [offline parser](abi.py) verifies the three 12-byte function records, corresponding 52-byte unwind records, stack and vector saves, and relocation targets in the saved COFF data. The original and adapted Linux assembly generated identical code, read-only data and text relocation sections.

## Verify the archived evidence

From the repository root with Python 3.11 or later, run

~~~bash
D=results/desktop/mxfp4-mapped/win64
python3 -BS "$D/verify.py" --desktop results/desktop
python3 -BS "$D/test_verify.py"
~~~

A standalone copy can omit `--desktop`. Negative tests cover swapped dependencies, missing assembly entries, mangled unwind data, a lost XMM6 check and incorrect row totals. The offline audit checks recorded hashes, counts and original observations. Rebuilding is necessary to repeat arithmetic or execute assembly.

## Rebuild from pinned sources

Use an x86-64 Linux host with AVX-512 VNNI, GNU C and C++ compilers, GNU binutils, CMake 3.24 or newer, Ninja, Git and Python. Start from a full llmcpu clone at the repository root. Use a temporary location that permits executable files.

~~~bash
set -eu
D=results/desktop/mxfp4-mapped/win64
work=$(mktemp -d)
python3 -m venv "$work/tools"
PY="$work/tools/bin/python"
"$PY" -m pip install ziglang==0.15.2
bash "$D/recover.sh" "$work/llmcpu"
"$PY" -Bu "$D/replay.py" --repo "$work/llmcpu" --out "$work/replay"
python3 -BS "$D/verify.py" --desktop results/desktop --replay "$work/replay/report.json"
~~~

[Recovery](recover.sh) uses `git archive` to export the desktop sources at llmcpu `800ef181599e6076f84b055275e0b6ebe4d3acce5fd5228023848c9ae5fc96da` in a fresh directory. On mirrors with different object IDs it locates the commit by subject and checks the pinned file hashes. It checks out llama.cpp `88405c1afe4557e6e90e078650d94d61a3a568aa` from the local dependency if available or fetches that revision from GitHub. The test uses the accelerated unpatched static GGML archives and the standalone candidate sources in this directory. No GGUF is needed.

The [replay](replay.py) independently builds a fresh COFF object and repeats the GCC bridge. It also prepares a direct machine-code check by placing the constant table after the Windows instructions at a 64-byte boundary. It resolves the 18 PC-relative displacements and emits the resulting bytes with ELF labels. It verifies the entire 5,984-byte image and entry offsets in the linked executable before running it. Both paths must reject the first caller and accept the corrected one. Temporary objects and executables are discarded after the run. The replay saves a small JSON report. Binary digests may depend on the build path and toolchain.

For an object-only check use `--coff-only` with a fresh `--out` directory. That mode requires the Zig compiler and these sources. It skips runtime coverage. A local Zig executable can be selected with `--zig`.
