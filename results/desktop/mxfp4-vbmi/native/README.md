# Native MXFP4 VBMI checks

The [candidate](../candidate.patch) adds two four-row kernels inside the existing mapped MXFP4 path. One handles a single activation and one handles a pair. The tests ran on Linux x86-64 with an AMD EPYC 9V74 and GNU 14.2.0. They cover numerical behavior, address boundaries, CPU dispatch and the Windows x64 calling convention. The [routed graph study](../graphs/README.md) measures latency, and the [model study](../model/README.md) checks the actual GPT-OSS 20B workload.

## Guard-page results

The [fixture](guard.cpp) places weights, Q8_0 inputs, scratch and results next to inaccessible pages. One weight layout ends exactly at a page boundary and the other leaves a one-byte gap. The twenty rows have a padded pitch. Input pointers run in reverse order. Prefix sentinels detect writes before the first output, and rejected helper calls must leave every output untouched.

The [enabled process](evidence/guard/vbmi.txt) covered **768 configurations**. Each of two input counts and two layouts ran twelve input variants with four rounding modes and all four combinations of flush-to-zero and denormals-are-zero. The tests included all 256 E8M0 encodings, zero and subnormal scales, alternating large codes, signed −128 at either end of the input, nonfinite activation scales and overflow.

| Reference | FP32 values | Coverage |
|---|---:|---|
| GGML mapped x86 row dot | 17,280 | Nine variants per layout, including signed −128 fallback |
| Earlier AVX-512 assembly | 19,200 | Ten variants per layout, including nonfinite and overflow cases |

The reference sets overlap. The stock comparison excludes three exceptional-scale variants. The direct assembly comparison excludes both signed −128 variants. It resets the floating-point exception flags before each call and requires the same resulting MXCSR, output bytes and prefix sentinel as the earlier kernel. In 128 signed-byte cases the common helper declined before any output write. The normal fallback reproduced the linked GGML row dot.

Each disabled control ran 48 cases in a fresh process and checked 1,080 values against GGML. None selected either VBMI function. Declines below refer to the common AVX-512 helper. It can still run the previous kernel when VBMI is disabled.

| Setting in addition to the baseline | Expected VBMI | Helper declines |
|---|---|---:|
| [Flag absent](evidence/guard/prior.txt) | Off | 8 |
| [Flag set to zero](evidence/guard/zero.txt) | Off | 8 |
| [Malformed value 01](evidence/guard/malformed.txt) | Off | 8 |
| [Stock dispatch](evidence/guard/stock.txt) | Off | 8 |
| [256-bit restriction](evidence/guard/width.txt) | Off | 48 |
| [VNNI disabled](evidence/guard/novnni.txt) | Off | 48 |
| [MXFP4 disabled](evidence/guard/nomx.txt) | Off | 8 |
| [Pairing disabled](evidence/guard/nopairs.txt) | Off | 8 |

Two independent QEMU invocations forced the candidate flag on a Haswell CPU profile without VBMI. [Run one](evidence/haswell-mx.txt) and [run two](evidence/haswell-mx2.txt) each had 48 helper declines and 1,080 stock matches. The earlier [Q4_0 smoke test](evidence/haswell.txt) exercises a separate prompt path. The two MXFP4 runs supply the fallback evidence for this candidate.

## Kernel and dispatch

The two new entry points require exactly 90 weight blocks and one or two activations. The surrounding helper checks row shape, scratch capacity and a usable 512-bit vector path. A signed −128 code declines the entire prepared strip to preserve GGML’s signed-byte behavior. The candidate requires the exact option value `1` and honors the existing stock, width, VNNI, MXFP4 and pairing controls.

The hardware check adds CPUID leaf 7, subleaf 0, ECX bit 1 to the existing AVX-512 VNNI, F, DQ, BW, VL and OS state checks. Compile-time tests in the patch cover a missing VBMI bit, VBMI without VNNI, missing ZMM state and an incomplete AVX-512 feature set.

A masked VMOVDQU16 selects 17 words. VPERMB duplicates payload bytes 1–16 and 18–33. VPERMT2B collects exponents at 0 and 17 in the first source and 64 and 81 in the combined index space for the second source. The masked-off byte at index 34 supplies zero extension. A signed maximum of the two integer expressions `(e − 1) << 23` and `(e + 1) << 21` produces the half-scale FP32 bits. The second expression supplies the exact subnormal representations for exponents zero and one. The [offline verifier](verify.py) checks both permutation tables and all 256 integer scale results.

The [default kernel suite](evidence/default.txt) explicitly invokes both new assembly entries on a capable host to check their arithmetic even when the option is absent. The [enabled suite](evidence/enabled.txt) additionally records both dispatch markers. The [AVX2 control](evidence/avx2.txt) disables AVX-512 and VNNI in software. The ordinary GGML expert graph checks passed across 72 layouts and worker counts. The [symbol record](evidence/symbols.txt) identifies both functions in the candidate server.

## Windows coverage

The pinned Linux test harness reassembles the Windows branches as ELF, removes PE unwind directives and calls them through System V to Win64 adapters. [Both new adapters](evidence/adapters.json) are present. The patched row tests select each new function directly and compare every result with the mapped reference. The [bridge log](evidence/win64.txt) confirms both selected kernels and the passing direct products. An intentional XMM6 clobber had to fail first.

| Bridge mode | Assembly wrappers entered across the whole suite |
|---|---:|
| Default accelerated dispatch with VBMI requested | 273 of 479 |
| 256-bit dispatch | 198 of 479 |
| AVX2 | 88 of 479 |
| Stock | 21 of 479 |

These totals include unrelated kernels. The adapter checks nonvolatile integer and XMM registers and MXCSR control bits. The [bridge driver](bridge.py) calls the pinned harness with tracing and VBMI enabled because its ordinary command-line entry clears tuning flags.

Zig 0.15.2 separately compiled both assembly units as x86-64 Windows MSVC COFF objects and [four C++ translation units](evidence/cross.txt) against the Windows GNU headers. The [COFF record](evidence/coff.json) contains the object and function hashes, entry offsets, runtime-function records, unwind codes, prologues and epilogues. The [parser](coff.py) verifies both symbols occur in the wide assembly object. Both take the fifth argument at stack offset 40. The single-input kernel needs no stack frame. The two-input kernel reserves 168 bytes and declares saves for XMM6 through XMM15. The COFF objects were inspected separately from the Linux bridge. No Windows application was linked or executed, and Windows exception handling and inference performance were not measured.

## Offline audit

From the repository root, use Python 3.11 or newer.

~~~bash
D=$PWD/results/desktop/mxfp4-vbmi
python3 -BS "$D/native/verify.py"
python3 -BS "$D/native/test_verify.py"
python3 -BS "$D/native/patches.py"
~~~

The [native manifest](manifest.json) covers the root patch, source fingerprints and native files. The four large kernel logs are represented by [original hashes and byte counts](evidence/logs.json) plus the relevant lines in their original order. [Selection code](records.py) retains MXFP4 checks, bridge modes and wrapper totals, the negative control and completion markers. Guard and emulation logs are retained in full. The offline tests reject missing or duplicated markers, changed counts, incorrect permutations, a lost clobber control, changed ABI records and malformed Windows compiler outcomes. Rebuilding is necessary to repeat the arithmetic.

The original proposal was a plain unified diff. Git’s release patch includes index metadata and function names on hunk headers. The [published copy](../candidate.patch) stores blank context lines without the original single space. The [patch verifier](patches.py) reconstructs both byte streams and checks their exact SHA-256 values against [build.json](../build.json). Options `--author NEW_FILE` and `--release NEW_FILE` can materialize those files for historical checks. All three forms describe the same five changes.

## Fresh build and replay

Use Linux x86-64 with AVX-512 VNNI and VBMI, Git, CMake 3.24 or later, Ninja, GNU C and C++, binutils and Python 3.11 or newer. Start in a full llmcpu clone. The build script creates a fresh, isolated source directory. Choose storage that permits execution.

~~~bash
set -eu
D=$PWD/results/desktop/mxfp4-vbmi
W=$(mktemp -d)/vbmi
bash "$D/native/build.sh" "$W"
~~~

[Recovery](build.sh) exports revision `567c6bc0affd2f3d119ff825d5f53a2afa337cdfc2daf71ee19b6ce4a003b54a` through Git. A mirror with a different object format can resolve the subject recorded in the build metadata. The runner checks [original](../base.sha256) and [patched](../candidate.sha256) file hashes. It reuses a local llama.cpp checkout or fetches `88405c1afe4557e6e90e078650d94d61a3a568aa` from GitHub. The result contains the patched source under `$W/source`, the candidate CMake build under `$W/candidate` and the unmodified b13171 checker under `$W/reference`.

For the complete set of controls use a Zig Python environment and QEMU user-mode x86-64 emulation. CPUs 2 and 1 are the recorded choices for guard and emulator processes. Change `GUARD_CPU` and `EMULATOR_CPU` if those logical CPUs are unavailable.

~~~bash
python3 -m venv "$W/tools"
"$W/tools/bin/python" -m pip install ziglang==0.15.2
export ZIG_PYTHON="$W/tools/bin/python"
export QEMU_X86_64=$(command -v qemu-x86_64)
test -x "$QEMU_X86_64"
bash "$D/native/run.sh" "$W/source" "$W/candidate" "$W/native"
python3 -BS "$D/native/verify.py" --fresh "$W/native/evidence"
~~~

The [runner](run.sh) always performs the Linux kernel, guard-page and Linux-hosted Win64 calling-convention checks. Leaving `ZIG_PYTHON` unset skips cross-compilation, and leaving `QEMU_X86_64` unset skips emulation. A fresh run may enter a different number of unrelated assembly wrappers on another host. It still needs both targeted dispatch markers and the required negative controls. No model files are needed for the native checks.
