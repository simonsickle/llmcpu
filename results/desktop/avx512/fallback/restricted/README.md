# Checking the AVX2-only attention build

The original Linux test build excluded the wide assembly module but compiled the generated attention file without `LLMCPU_TEST_AVX2_ONLY`. The resulting object still contained AVX-512 routines. This was a gap in the isolated build check. The [ordinary binary on emulated AVX2 profiles](../attention/README.md) selected the fallback correctly.

The [change](restricted.patch.gz) passes the same test definition to `desktop-ops.cpp`. With GNU binutils, [the Linux build](../../../../../scripts/build_desktop.sh) now disassembles that object in test mode and requires at least one instruction, zero EVEX prefixes and zero `vpdp` instructions. Even a 256-bit instruction can require AVX-512VL.

## Object measurements

Each row is a separate GCC 14.2 Release build on Linux x86-64. The [original control](opsbefore.log) and the [two corrected controls](opsafter.log) start at `1a9d2f6`. The fourth row uses the [paired prefetch candidate](../../../kv-wide/hint/README.md) with the same build fix.

| Source | Test option | Instructions | EVEX | ZMM references |
| --- | --- | ---: | ---: | ---: |
| Original | On | 78,543 | 134 | 124 |
| Corrected | On | 78,185 | 0 | 0 |
| Corrected | Off | 78,543 | 134 | 124 |
| Prefetch candidate, corrected | On | 78,185 | 0 | 0 |

The normal build retains its wide functions. The restricted objects contain neither paired AVX-512 function. Counts refer only to this translation unit and can vary by compiler and flags.

The [full restricted build](fullbuild.log.gz) of the prefetch candidate passed its native kernel and stock dispatch checks. A separate linked [guard](../../../kv-wide/hint/guard.sh) verified 945 worker chunks in 18 processes. None entered the paired AVX-512 path even with the selector requested. [Binary digests](proof.sha256) and [guard transcripts](guard/receipts.sha256) identify this run. No inference timings were collected here.

## Replay

Check the original evidence from the repository root with Python 3.11 or newer.

~~~bash
d=results/desktop/avx512/fallback/restricted
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/verify.py"
~~~

To rebuild the four individual objects, use Linux x86-64, GNU binutils, `patch`, the full SHA-256 history, CMake, Ninja and the [desktop dependencies](../../../../../DESKTOP.md#linux-x86-64) including llama.cpp b13171. If the initial build installed CMake and Ninja in `.venv`, activate it first. The replay checks the instruction properties of fresh builds. `--exact` on the verifier additionally requires identical object digests and instruction counts.

~~~bash
work=$(mktemp -d)/objects
bash "$d/replay.sh" "$work"
~~~

For the full fallback run, continue in the same shell on an AVX2-capable system.

~~~bash
src="$work/hint/src"
(cd "$src" && JOBS=1 bash scripts/build_desktop.sh --offline --test-avx2)
bash results/desktop/kv-wide/hint/guard.sh "$src" "$src/build/desktop-avx2" "$work/guard" restricted
~~~
