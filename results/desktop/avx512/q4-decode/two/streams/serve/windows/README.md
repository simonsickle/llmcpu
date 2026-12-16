# Win64 checks for two-input Q4_K projections

[Model study](../README.md) · [Adapter and object record](report.json) · [Verifier](confirm.py)

The two AVX-512 VNNI kernels use four separate weight streams and write one array of FP32 scores per input. The hinted kernel finishes in the plain kernel's loop. This check verifies that the transfer preserves the Windows x64 stack frame and that both entry points calculate the same scores as the reference paths.

## Shared final group

The [assembly](../../split.inc) takes six arguments. The registers `RCX`, `RDX`, `R8` and `R9` hold the block count, first destination, weights and prepared panel, respectively. The kernel loads the row count from `[rsp+40]` and the second destination from `[rsp+48]` before reserving 168 stack bytes. Both functions save the low 128 bits of XMM6 through XMM15 at the same offsets.

| Entry | Code bytes | Prefetch per block | Return path |
| --- | ---: | --- | --- |
| `llmcpu_q4dual_split` | 1,908 | None | Restores its own frame |
| `llmcpu_q4dual_t0_2` | 1,982 | Two T0 hints per stream, 304 and 368 bytes ahead | Transfers to the plain loop with its frame intact |

There are three transfers from the hinted kernel to `split+0x94`. They cover a row shorter than two blocks, an initial group of just four rows and the final group of a longer strip. The target lies after the plain function's 82-byte prologue and shared setup. It starts the group by clearing the accumulators. The jump retains the caller's return address, stack pointer and saved registers. The plain epilogue restores them once. This internal branch does not enter another public adapter.

Zig assembles the complete Windows COFF object. The verifier checks the two function ranges and the three relocations per range in `.pdata`. Both `.xdata` records must describe the same stack allocation, prologue length and ten register saves. The verifier checks the opening and closing instructions, every branch target and the eight hint addresses. The linked Linux bridge and the COFF object must agree on the instruction bytes after normalizing alignment NOPs and RIP-relative table displacements. All 17 referenced 64-byte table loads per function must resolve to the [screened contents](../../capture.py). The object hash excludes the COFF timestamp.

## Linux execution

The [Linux helper](../../../../../../../../scripts/check_win64_abi.py) builds the Windows assembly entry paths as ELF and calls them through [adapters](../../../../../../../../tests/win64_abi.S). The adapters check the preserved general registers, XMM6 through XMM15 and MXCSR control bits after every call. A separate process deliberately clobbers XMM6 and must exit with status 90.

The [same fixture as the Linux study](../check.cpp) counts calls to the panel packer, original row product and two new kernels with linker wrappers. The verifier separately reads the adapter coverage bytes and checks the dispatch messages, including a successful selection with tracing off. A one-byte read tests a known adapter even when no Q4_K route is active.

* One launch checks 805 [protected input and output layouts](../../check.cpp) through both new entry points.
* Ten launches check direct dispatch, invalid shapes, padded strides, worker boundaries and output bytes.
* Twenty settings run twelve GGML graphs each. These include dense and routed projections, invalid selectors, disabled dispatch and forced AVX2. Only eligible dense pairs may enter a new kernel.

This tests calling conventions on Linux and inspects the Windows object statically. Native Windows loading, exception unwinding, runtime behavior and performance remain untested.

## Verify the record

Run from this directory with Python 3.11 or newer. Keep the [native verifier](../native.py) with the study.

~~~bash
set -euo pipefail
sha256sum -c SHA256SUMS
python3 -BS confirm.py --check report.json --pins ../launch.sha256 --build ../build.json
~~~

## Repeat on Linux

Rebuild the [measured source](../README.md), including the static Linux `check-kquants` and `llama-server` targets. Set `s` to that source tree's absolute path. Keep the original screen in the checkout. Use GNU binutils, Zig, an executable temporary directory and an AVX-512 VNNI CPU. Use `--zig python-zig` for the Python package.

~~~bash
set -euo pipefail
w=$(mktemp -d)
python3 -BS confirm.py --source "$s" --zig zig >"$w/replay.json"
python3 -BS confirm.py --check "$w/replay.json"
~~~

Fresh build hashes may differ. Add `--pins ../launch.sha256 --build ../build.json` to require the original Linux products and sources.
