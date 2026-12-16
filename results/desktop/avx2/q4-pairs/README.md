# Sharing work between two Q4_K rows on AVX2

[Results](summary.md) · [All pairs](raw.log) · [Assembly](kernel.inc) · [Correctness and timing harness](check.cpp)

The [four-row AVX-512 implementation](../../avx512/q4-decode/four/README.md) shares an activation across output rows. Here we test whether an AVX2 processor can benefit from doing two at a time. Each 128-bit half of a YMM register handles one weight row. Preparing the activation duplicates the code bytes and doubles temporary storage from 288 to 576 bytes per input block. The new loop decodes both rows' scale fields together. An odd final row uses the existing single-row operation.

The [probe](quick.py) compiles the existing and proposed assembly in the same object with AVX-VNNI and AVX-512 disabled. It checks the disassembly for unexpected instructions. The [generator](patch.py) also produces an experimental dispatch change. This probe calls the assembly directly and leaves that dispatch change unapplied.

**Keep the existing single-row loop.** Across the three runs, the two-row option won just one of 48 pairs at the two largest matrix sizes. At the smaller sizes, it won 26 of 48. The dispatcher remains unchanged in the runtime.

The first run used logical CPU 1 on a Linux AMD EPYC 9V74 guest. Some pair times varied considerably, so we reran the same [binary](programs.sha256) once on CPU 1 and once on CPU 2. The two repeats include the Linux check and all four sizes. They are follow-ups on the same machine. This CPU also supports AVX-512. Results for AVX2 on this host may differ from those on other processors. These tests do not measure laptop performance or energy use.

## Correctness

The test covers 14 block counts from 1 through 256 and seven row counts from 2 through 65. It uses three placements between guard pages and rounds to nearest, downward, upward and toward zero. Inputs include negative 128 and extreme 16-bit sums. The two assembly paths must agree bit for bit on every output, including odd tails. A separate scalar implementation reconstructs the first two rows and the last row. The harness checks padding around output and temporary storage.

The probe also builds a Windows COFF object with unwind sections and tests the Microsoft x64 entry points through a Linux bridge. All timing uses the Linux calling convention.

## Timings and replay

Each setting runs once before measurement. Each of the eight pairs repeats the same matrix 24 times per setting. Both activation preparation and dot products count toward elapsed time. All output rows must still match after every pair. The [checker](verify.py) verifies the shape sequence, order, 96 per-pair ratios, medians and win counts.

Run from the repository root with Python 3.11 or later. The history check reads the measured source files from Git. Omit that option for an offline check without history.

~~~sh
d=results/desktop/avx2/q4-pairs
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/verify.py" --history
~~~

To repeat on Linux, use an x86-64 CPU with AVX2, FMA and F16C, GCC, Clang and GNU binutils. The original test used GCC 14.2 and Zig's Clang 20.1.2. Set `ZIG=python-zig` to use the same cross compiler or leave it unset for standalone Clang. Choose an available logical CPU. The temporary build uses the [recorded source revision](base.txt) and writes its own results.

~~~bash
set -euo pipefail
d=results/desktop/avx2/q4-pairs
w=$(mktemp -d)
git archive "$(cat "$d/base.txt")" src/desktop/{kquants.S,q4raw_256.inc,dispatch.cpp} | tar -x -C "$w"
(cd "$w" && sha256sum -c - < "$OLDPWD/$d/inputs.sha256")
taskset -c 1 python3 -BS "$d/quick.py" "$w" "$w/probe" --windows --time
taskset -c 1 "$w/probe/probe" --time
taskset -c 2 "$w/probe/probe" --time
~~~
