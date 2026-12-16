# Windows calling convention for Q4_K prefetch

[Linux model tests](../summary.md) · [Results](report.json) · [Checker](confirm.py) · [Original four-row check](../../../windows/README.md)

The two prefetch variants and the original four-row function take the same six arguments. The [adapter](../../../../../../../../scripts/check_win64_abi.py) assembles their Windows instructions into ELF objects on Linux. The [bridge](../../../../../../../../tests/win64_abi.S) places the row count and stride on the stack, checks the preserved integer registers, XMM6 through XMM15 and the MXCSR control bits after every call, and detects a deliberate XMM6 clobber in a separate process.

Each of seven launches runs `check-win64 --raw-q4` against the same reference. The checker reads individual wrapper coverage bytes at exit. The enabled tests include unaligned inputs, 4, 8 and 16 rows per direct call, block counts from 1 through 513 at selected sizes and four rounding modes. Each run also exercises 36 complete GGML graphs.

* **Direct calls** exercise both candidate functions on the AVX-512 host, even when application dispatch has prefetch disabled. The original four-row function is also needed for widths below each hint threshold.
* **Dispatch markers** distinguish the two opt-in settings. The controls include a hint without four-row dispatch, plain four-row dispatch and a misspelled hint with a trailing space.
* **AVX2 controls** request each hint and disable AVX-512 and VNNI. None of the three four-row wrappers may run.

The separate Zig assembly check inspects the x86-64 COFF object. Each function must have its own runtime function table entry and matching unwind record. The three prologues must match the original Windows stack and register saves. The checker disassembles the functions and verifies all eight hint addresses per variant. Object and section hashes identify the build. The normalized object hash treats the COFF timestamp as zero.

These checks cover Linux execution through the Windows calling convention and cross-assembly. They leave native Windows loading, exception handling and performance untested.

## Check the record

From this directory, use Python 3.11 or newer. Verification uses the archived [source manifest](../launch.sha256) and [Linux build receipt](../build.json). It needs neither model weights nor the current runtime sources.

~~~bash
sha256sum -c SHA256SUMS
python3 -BS confirm.py --check report.json --pins ../launch.sha256 --build ../build.json
~~~

## Run the probes

Use the [model study instructions](../README.md) to reconstruct the measured change and build the normal static Linux targets including `check-kquants` and `llama-server`. Set `s` to that source directory. Use an AVX-512 VNNI host with GNU binutils, an executable temporary directory and Zig. Replace `zig` with `python-zig` if needed.

~~~bash
set -euo pipefail
w=$(mktemp -d)
python3 -BS confirm.py --source "$s" --zig zig >"$w/replay.json"
python3 -BS confirm.py --check "$w/replay.json"
~~~

For the original build, add `--pins ../launch.sha256 --build ../build.json` to bind the test object and both Linux binaries to the model measurements. A rebuilt executable can have a different digest. The checker reads every source file from the supplied tree, including the original adapter and test fixtures.
