# Win64 checks for four Q4_K inputs

[Server study](../README.md) · [Assembly](../../quad.inc) · [Verifier](confirm.py) · [Recorded checks](report.json)

The four-input AVX-512 VNNI kernel takes five arguments. The row count controls both the distance between weight streams and the output offsets. A misplaced stack argument could change every score or write past the output buffer. This check compares all five arguments at the Windows x64 entry and checks the generated Windows object separately.

## Calling convention

The [Linux helper](../../../../../../../scripts/check_win64_abi.py) builds the Windows assembly path as ELF and links the desktop checker through [SysV to Win64 adapters](../../../../../../../tests/win64_abi.S). Each adapter sets a coverage byte on entry. On return it checks the preserved general registers, the low 128 bits of XMM6 through XMM15 and the MXCSR control bits. The startup probe verifies both stack slots of a six-argument call. In a separate process the same probe deliberately clobbers XMM6 and the checker must exit with status 90.

The verifier records the original `llmcpu_q4_four` request and the output address of `llmcpu_q4rows_pack4` on the calling thread. A short assembly wrapper examines the actual Win64 arguments.

| Location on entry | Required value |
| --- | --- |
| `ECX` | Block count, equal to the width divided by 256 |
| `RDX` | Original array of four input and output descriptors |
| `R8` | Original weight pointer |
| `R9` | Freshly packed panel aligned to 64 bytes |
| `[rsp+40]` | Original 32-bit row count |

The wrapper checks that `rsp+8` is 16-byte aligned and jumps directly to `llmcpu_q4quad_split`. It leaves the return address, home space and nonvolatile registers intact. A successful call must pass through one pack and one kernel entry in that order. A rejected call must do neither. An ordinary row product can use the same packer outside the four-input dispatcher.

## Direct products and controls

Each of 13 fresh `--raw-q4` processes runs 1,620 four-input calls. The checker tests 8, 12 and 68 rows at 1, 2, 3, 6, 10, 35, 38, 121 and 122 blocks under all four MXCSR rounding modes. At every setting it tries nine invalid dimensions or strides and five unsafe memory layouts before the disjoint buffers. The 122-block panel exceeds the 144 KiB worker buffer. The remaining 96 disjoint products must match the stock dots and preserve output guards when the selector is active.

| Launches | Expected selection |
| --- | --- |
| `four`, `silent` | Four-input split, including one process with tracing off |
| `mixed`, `hinted` | Four-input split and the requested two-input variant, with narrow grouping also requested |
| `narrow`, `avx2` | Grouped 256-bit VNNI or AVX2 products with both wide selectors requested |
| `off`, `zero`, `invalid` | Four-input selector unset, zero or `01` |
| `pairs-off`, `sgemm-off`, `raw-off`, `stock` | All three selectors requested and blocked by a separate control |

The verifier compares coverage bytes and trace messages separately. It hashes the sorted observations of width, byte stride, rows, input count, rounding mode and acceptance, then reconstructs that digest independently. Each process also checks 36 dense and routed GGML graphs against stock. The direct products supply the four-input entry coverage.

## Windows object

Zig assembles the complete `kquants_vl.S` as AMD64 COFF. The verifier checks the 2,983-byte function range, the three `.pdata` relocations and the `.xdata` unwind record. The 77-byte prologue loads the fifth argument before allocating 168 bytes and saving ten vector registers. The epilogue restores those registers and the original stack pointer. Both loop branches must stay inside the function.

The linked adapter executable and the Windows object must match the screened Win64 instruction digest after normalizing alignment NOPs and table displacements. The verifier resolves all 17 table reads and compares the actual 64-byte values with the [Linux build record](../build.json). Native Windows execution, loader behavior, exception unwinding and performance remain untested.

## Verify the archive

Run from this directory with Python 3.11 or newer.

~~~bash
set -euo pipefail
sha256sum -c SHA256SUMS
python3 -BS confirm.py --check report.json --pins ../launch.sha256 --build ../build.json
~~~

## Repeat on Linux

Follow the [build instructions](../README.md) through the static Linux `check-kquants` and `llama-server` targets. Set `s` to that source tree's absolute path. Use an AVX-512 VNNI CPU, GNU Binutils, an executable temporary directory and Zig. The example uses the Python package's `python-zig` command. Use `--zig zig` for a standalone installation.

~~~bash
set -euo pipefail
w=$(mktemp -d)
python3 -BS confirm.py --source "$s" --zig python-zig >"$w/report.json"
python3 -BS confirm.py --check "$w/report.json"
~~~

Add `--pins ../launch.sha256 --build ../build.json` to require the published source and Linux product hashes. A new build can have different product hashes.
