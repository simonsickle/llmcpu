# Windows x64 calls for mixed Q4_K and Q6_K

[Combined measurements](../summary.md) · [Adapter and object record](report.json) · [Check script](confirm.py)

The two assembly entries both receive six arguments. On Windows x64 the last two come from the stack. The [Linux adapter](../../../../../../scripts/check_win64_abi.py) builds the Windows instruction paths and uses the [register checker](../../../../../../tests/win64_abi.S) to inspect preserved registers and floating-point controls. A deliberate XMM6 clobber tests the checker itself.

For each of the two fixtures, the harness clears the option variables, tries each option separately, enables both together and then restricts the CPU path to AVX2 with both options set. The disabled Q6_K fixture can reject every call before entering assembly. An independent one-byte read must exercise the bridge in every process. Each optimized function must run only for its own fixture with its switch enabled and AVX-512 available. The fixtures check active products against the reference. Individual wrapper coverage and dispatch markers must agree. The restricted tests must show neither AVX-512 nor VNNI dispatch.

The [earlier adapter tests](../../four/windows/README.md) supply the fixture settings. The [cross-assembly inspector](../../four/prefetch/models/windows/README.md) uses Zig and GNU Binutils to check the Windows x64 object. The Q4_K and Q6_K entry points have distinct instruction bodies, distinct unwind entries and the same prologue. The Linux tests do not cover native Windows loading, exceptions or timing.

## Verify the record

Run from this directory with Python 3.11 or newer. Keep both earlier sets of test scripts in place. The verifier checks their hashes, the original [sources and server](../launch.sha256), the [build receipt](../build.json), the wrapper counts, the flag combinations and the object metadata. This step requires neither weights nor a compiler.

~~~bash
set -euo pipefail
sha256sum --quiet -c SHA256SUMS
python3 -BS confirm.py --check report.json --pins ../launch.sha256 --build ../build.json
~~~

## Repeat on Linux

Build the [measured source](../README.md) with the normal static libraries and both `check-kquants` and `llama-server`. Set `s` to the absolute path of that source tree. On an AVX-512 VNNI Linux host with an executable temporary directory, run the following commands. Replace `zig` with `python-zig` when using the Python package.

~~~bash
set -euo pipefail
w=$(mktemp -d)
python3 -BS confirm.py --source "$s" --zig zig >"$w/replay.json"
python3 -BS confirm.py --check "$w/replay.json"
~~~

On the original machine, add `--pins ../launch.sha256 --build ../build.json` to bind the replay to the exact server, test object and executable. A new build path or toolchain can change their hashes.
