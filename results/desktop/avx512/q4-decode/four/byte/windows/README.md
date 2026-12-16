# Windows x64 checks for four-row Q4_K byte dots

[Model trial](../README.md) · [Probe](probe.c) · [Verifier](confirm.py) · [Report](report.json)

The original and byte-dot loops each matched all 7,168 prepared one-row scores bit for bit. These tests exercise the Windows calling convention on Linux. They do not measure Windows throughput, test the Windows loader or trigger exception unwinding on Windows.

## What runs

The [adapters](../../../../../../../tests/win64_abi.S) run the Windows assembly for panel preparation, the one-row reference and both four-row loops. All four entries must run. The [six-argument helper](../../../../q5-decode/four/windows/confirm.py) checks the block count, output pointer, weight pointer and prepared input in registers. It also checks the row count and stride at offsets 40 and 48 from the entry stack pointer. The probe checks output guards, stack alignment, nonvolatile registers, XMM6 through XMM15 and MXCSR controls. A separate deliberate XMM6 clobber must produce the expected diagnostic and exit code 90.

Each loop sees two patterns of inputs, including alternating groups of −128 and 127 with maximum four-bit codes. It uses all four rounding modes, block counts 1, 2, 3, 6, 10, 35, 38 and 121, and row counts 8, 12, 24 and 68. Weights begin one byte past a 64-byte boundary.

Zig produces a separate Windows COFF object. The [object reader](../../../four-inputs/serve/windows/confirm.py) checks code boundaries, relocations, the 168-byte stack frame, saved registers and unwind information. Both loops have the same calling convention. The byte-dot loop uses 16 `VPDPBUSD`, eight `VPERMT2W` and four `VPDPWSSD` instructions. The original uses 16 `VPMADDUBSW` and eight `VPDPWSSD`. After normalizing alignment padding and relocated table offsets, each Windows loop must match its Linux-hosted counterpart in instruction bytes, branches and resolved constants.

## Audit offline

Run from this directory with Python 3.11 or newer. Keep the earlier Q5_K and Q4_K verifiers in the checkout.

~~~sh
sha256sum -c SHA256SUMS
python3 -BS confirm.py --check report.json --pins ../launch.sha256 --build ../build.json
~~~

## Repeat on Linux

Use a Linux x86-64 host with AVX-512 VNNI, a GNU C toolchain, Binutils, Zig and an executable temporary directory. Set `s` to the source tree prepared in the [model trial](../README.md). With the Zig Python package, use `--zig python-zig`.

~~~bash
set -euo pipefail
w=$(mktemp -d)
python3 -BS confirm.py --source "$s" --zig zig >"$w/report.json"
python3 -BS confirm.py --check "$w/report.json"
~~~

This probe builds its own executable and needs no model weights. A source-only run omits Linux product hashes. If the Linux server and checker are present, the verifier also checks both symbols in each binary and records both hashes. Locally rebuilt products may have different hashes.
