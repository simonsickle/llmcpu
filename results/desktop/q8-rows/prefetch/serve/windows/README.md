# Win64 checks for eight-row Q8_0 decoding

[Model study](../README.md) · [Adapter and COFF record](report.json) · [Verifier](confirm.py)

The [Linux bridge](../../../../../../scripts/check_win64_abi.py) calls the assembly's Windows entry points on an AVX-512 VNNI CPU. Four functions are checked. The original loop reads one block at a time. The other three read two blocks per iteration. Two of those issue software prefetch hints.

| Loop | Hint distance | Byte displacement | VNNI dot instructions per loop body |
| --- | ---: | ---: | ---: |
| Original | None | — | 4 |
| `t0_8` | 8 blocks | 272 | 8 |
| `t1_16` | 16 blocks | 544 | 8 |
| `unroll` | None | — | 8 |

The [adapter](../../../../../../tests/win64_abi.S) puts the first four arguments in RCX, RDX, R8 and R9 and passes the row pitch on the stack. It checks preserved integer registers, XMM6 through XMM15 and MXCSR control bits after every call. A deliberate XMM6 clobber must fail in a separate process with exit code 90. A known byte read exercises an assembly wrapper in every positive run, even with all four Q8 entries disabled.

The [same tests as on Linux](../check.cpp) count calls through linker wrappers. The verifier also inspects the bridge's coverage bytes independently of the runtime trace. The 28 launches cover the following cases.

* One process directly exercises all four loops on 165 protected views. The [fixture generator](../native.py) reuses the [previous page checks](../../check.cpp).
* Eight settings exercise the dense and routed paths, padding, signed fallback and incomplete strips. An eligible strip must use the original loop for its last group of eight rows. Only the two valid hint settings and the unroll control may reach a new kernel.
* Nineteen settings each run six GGML graphs, checking output bytes and call counts. Eleven settings disable the wide route, including a forced AVX2 run for each new loop. None of the four monitored Q8 wrappers may run in those cases.

Zig also assembles the actual Windows x86-64 COFF object. The verifier resolves each function's bounds and unwind relocations in `.pdata`, checks the `.xdata` record against the 168-byte frame and checks the fifth argument load, register saves and return sequence. Disassembly must show eight hints of the expected kind and distance in each hinted loop and none in the other two. The object digest excludes the COFF timestamp.

This is a calling-convention check on Linux and static inspection of a Windows object. Native Windows loading, unwinding, execution and speed remain untested.

## Check the archive

Use Python 3.11 or newer from this directory.

~~~bash
sha256sum -c SHA256SUMS
python3 -BS confirm.py --check report.json --pins ../launch.sha256 --build ../build.json
~~~

## Repeat the comparison

Reconstruct the [study source](../README.md) in `$s` and build its Linux static targets `check-kquants` and `llama-server`. Keep the earlier study and the original fixture files in place. Use GNU binutils, Zig and an executable temporary directory on an AVX-512 VNNI machine. Substitute `python-zig` for `zig` when appropriate.

~~~bash
set -euo pipefail
w=$(mktemp -d)
python3 -BS confirm.py --source "$s" --zig zig >"$w/replay.json"
python3 -BS confirm.py --check "$w/replay.json"
~~~

A fresh build may produce different hashes. To require the recorded Linux products and source hashes, add `--pins ../launch.sha256 --build ../build.json` to the verification command.
