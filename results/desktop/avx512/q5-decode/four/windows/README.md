# Q5_K strip checks for the Windows x64 calling convention

[Server comparison](../README.md) · [Probe](probe.c) · [Verifier](confirm.py) · [Results](report.json)

Both four-row paths matched their corresponding one-row kernels on all **5,632 FP32 scores**. The two paths differ in how they round the minimum correction. Of the 2,816 positions tested per path, 523 produced different bits between split multiply-add and fused multiply-add. Checking each path against its own reference matters.

The Linux test executes the Windows assembly entry points through [calling convention adapters](../../../../../../tests/win64_abi.S). The [adapter generator](../../../../../../scripts/check_win64_abi.py) sets a coverage flag on entry. The test requires all five entries, including panel preparation, both one-row references and both four-row kernels. It compares results across all four MXCSR rounding modes, block counts 1, 2, 3, 6, 10, 35, 38 and 121, and row counts 8, 12 and 68. Each strip uses unaligned weights and an output buffer with a guard word on each side.

Before jumping to each four-row kernel, a small assembly wrapper verifies stack alignment and all six arguments. It checks the block count in ECX, output in RDX, weights in R8 and prepared input in R9. It reads the 32-bit row count at RSP+40 and the 64-bit row stride at RSP+48. After the call, the adapters check nonvolatile general registers, XMM6 through XMM15 and MXCSR control bits. A deliberate XMM6 clobber in a separate process must trigger the expected diagnostic and exit code 90.

Zig also assembles the Windows object. The [COFF reader](../../../q4-decode/four-inputs/serve/windows/confirm.py) checks both function ranges, all unwind relocations, the 168-byte allocation and ten register saves. The split kernel spans 1,612 bytes and the fused kernel 1,606. Each reads twelve 64-byte constants. After normalizing alignment padding and relocated table offsets, the Windows instruction bytes and resolved constants must match those executed by the Linux probe. Native Windows execution, exception unwinding and performance remain untested.

## Verify the archive

Run in this directory with Python 3.11 or newer. The launch and build records identify the server and checker from the same source tree. The probe builds its own executable and uses no model weights.

~~~bash
set -euo pipefail
sha256sum -c SHA256SUMS
python3 -BS confirm.py --check report.json --pins ../launch.sha256 --build ../build.json
~~~

## Repeat on Linux

Use an x86-64 Linux host with AVX-512 VNNI, GNU C and Binutils, Zig and an executable temporary directory. Set `s` to the source directory from the [build instructions](../README.md). With the Zig Python package, substitute `python-zig` for `zig` in the next command.

~~~bash
set -euo pipefail
w=$(mktemp -d)
python3 -BS confirm.py --source "$s" --zig zig >"$w/report.json"
python3 -BS confirm.py --check "$w/report.json"
~~~

A source-only replay omits Linux product hashes. With both binaries built, the verifier records their hashes before and after the probe. A local rebuild can change the hashes.
