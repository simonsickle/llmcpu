# Windows calling convention for three MXFP4 rows

[Model study](../README.md) · [ABI record](report.json) · [Checker](confirm.py) · [Assembly](../../triple.inc)

The [Linux adapter](../../../../../../scripts/check_win64_abi.py) assembles the Windows instructions into ELF objects and creates a wrapper for every kernel. The [bridge](../../../../../../tests/win64_abi.S) passes the first four integer or pointer arguments in RCX, RDX, R8 and R9. It checks the preserved integer registers, XMM6 through XMM15 and the MXCSR control bits on each return. A deliberate XMM6 clobber must produce exit code 90 in a separate process.

The checker links the [same direct tests and GGML graphs](../check.cpp) through these wrappers. A byte read exercises the bridge in every launch, including cases that reject all triple calls. The test reads the four individual wrapper coverage bytes at shutdown.

* With `LLMCPU_MX_TRIPLE=1`, the activation packer, weight packer and dot product must all run. The direct checks cover 64 and 128 output rows, protected input and output boundaries and 64 signed-byte declines. The graph check compares 103,680 scaled scores across nine expert graphs and checks how often the dot product ran.
* The unset switch, an invalid value with a trailing space and a forced AVX2 fallback must leave all three new wrappers untouched. The graph check still compares all 103,680 scores in each case.

A separate Zig cross-assembly produces x86-64 Windows COFF. The checker resolves the three function ranges from `.pdata`, checks their unwind relocations and `.xdata` records, then compares the machine instructions for register saves and restores. The activation packer and dot product use 168-byte stack frames. The weight packer is a leaf without a stack frame. The dot product must contain 24 AVX-512 VNNI byte dot instructions and 24 FP32 fused multiply-adds. The normalized object hash excludes the COFF timestamp.

These probes cover Linux execution under the Windows calling convention and static inspection of the Windows object. Native Windows loading, exception handling and performance remain untested.

## Verify offline

From this directory, use Python 3.11 or newer.

~~~bash
sha256sum -c SHA256SUMS
python3 -BS confirm.py --check report.json --pins ../launch.sha256 --build ../build.json
~~~

## Repeat on Linux

Use the [study instructions](../README.md) to build the static Linux targets `check-kquants` and `llama-server`. Set `s` to the reconstructed source directory. Use GNU binutils, Zig, an executable temporary directory and an AVX-512 VNNI CPU. Keep the previous studies in place for the [fixture generator](../native.py). Replace `zig` with `python-zig` if appropriate.

~~~bash
set -euo pipefail
w=$(mktemp -d)
python3 -BS confirm.py --source "$s" --zig zig >"$w/replay.json"
python3 -BS confirm.py --check "$w/replay.json"
~~~

A rebuilt server can have a different hash. Add `--pins ../launch.sha256 --build ../build.json` to check against the original Linux build.
