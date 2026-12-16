# Windows x64 checks for shared Q4_K rows

[Model study](../README.md) · [Verifier](confirm.py) · [Adapter and COFF record](report.json)

The Linux [calling-convention test](../../../../../../scripts/check_win64_abi.py) executes the Windows assembly paths through [adapters](../../../../../../tests/win64_abi.S). The verifier relinks the real `check-kquants --raw-q4` tests with those adapters and records which entries run. Zig separately assembles the two Windows COFF objects for static inspection.

## Coverage on Linux

Each launch checks raw dots, prepared inputs and 36 GGML graphs against the stock reference. The existing [padded-strip test](../../../../../../tests/q4raw.inc) uses four 256-column blocks per row. Its 35 weight rows have a stride of 720 bytes, including 144 bytes of padding. Linker wrappers check the original input pointers, the two panel regions, the output descriptors, the weight pointer and both stack arguments for this case.

| Inputs | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Group widths | 2 | 3 | 4 | 3 + 2 | 3 + 3 | 4 + 3 | 4 + 4 |

Each record's `panels` rows give the requested inputs, inputs processed through the new strips and the group widths as successive digits. For example, `[5,5,32]` means a group of three followed by a group of two. Disabled settings must report zero new work for every count.

The selector must be exactly `LLMCPU_Q4_RAW_BATCH=1`. Unset, zero, malformed and full-width AVX-512 controls keep the new kernels off. The enabled runs cover AVX2 and 256-bit VNNI. The runtime prefers VEX when available. On an EVEX-only VNNI host the VNNI entry branches to its AVX-512VL counterpart before changing the stack. A separate linker wrapper records that branch and jumps directly to the destination with the Windows arguments intact. The `hardware` fields identify VEX support, EVEX support and the active VL selector in that order.

The adapters check nonvolatile integer registers, XMM6 through XMM15 and MXCSR control bits. A deliberately corrupted XMM6 must cause exit status 90. A known one-byte read exercises an adapter even with the feature disabled.

## Windows object checks

The verifier inspects the preparation function and three product widths in each of the AVX2, VEX VNNI and EVEX VL families. Preparation takes its group width from `[rsp+40]`. Each product loads the row count from `[rsp+40]` and the full byte stride from `[rsp+48]`. The products save ten nonvolatile XMM registers and allocate 168 bytes. The check covers the `.pdata` ranges and relocations, `.xdata` unwind information, argument loads, register saves and restores, return sequences, lookup tables and VNNI branch targets.

Each 256-bit VNNI block has 12, 21 or 28 signed-word dot instructions for two, three or four inputs respectively. The AVX2 loops must have none. Both VNNI encodings are checked statically. Dynamic coverage depends on the host processor. The COFF hash excludes the timestamp. Native Windows loading, exception unwinding and performance remain untested.

## Verify the record

From this directory, use Python 3.11 or newer.

~~~bash
set -euo pipefail
sha256sum -c SHA256SUMS
python3 -BS confirm.py --check report.json --pins ../launch.sha256 --build ../build.json
~~~

## Repeat on Linux

Rebuild the [measured source](../README.md) with its static Linux `check-kquants` and `llama-server` targets. Set `s` to the absolute path to that source tree. Use a Linux AVX-512 VNNI host with GNU binutils, Zig and an executable temporary directory. For the Zig Python package use `--zig python-zig`.

~~~bash
set -euo pipefail
w=$(mktemp -d)
python3 -BS confirm.py --source "$s" --zig zig >"$w/replay.json"
python3 -BS confirm.py --check "$w/replay.json"
~~~

Fresh binary hashes may differ. To require the recorded source and product hashes, add `--pins ../launch.sha256 --build ../build.json` to the verification command.
