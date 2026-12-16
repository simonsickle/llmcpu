# Bounded prefetch in the four-row Q4_K kernel

[Results](summary.md) · [All 686 observations](timings.tsv) · [Capture receipt](receipt.json) · [Guard checks](guard.log)

Two variants qualified for a model test. Fetching two blocks ahead with T0 won 76 of 84 streaming comparisons, with a geometric mean speedup of 1.129×. Fetching six blocks ahead with T1 won 56 of 84 at 1.060×. Both lost slightly on the repeated strip. Moving the T0 hint to four blocks ahead slowed the streaming work overall.

The [production AVX-512 VNNI kernel](../README.md) traverses four streams of mapped-layout Q4_K weights. This one-worker Linux experiment asks whether explicitly requesting future weight cache lines improves that loop. It uses synthetic data and an already prepared Q8_K activation. It measures the kernel alone. It does not estimate end-to-end generation, multi-worker scaling, disk throughput or GPU performance.

The [generator](generate.py) extracts the original assembly and makes six variants. The labels combine a cache hint (`t0` or `t1`) and a distance in 144-byte Q4_K blocks (2, 4 or 6). Each iteration hints bytes 16 and 80 of the future block on all four streams. The code suppresses hints on the final group of four rows and when the distance exceeds the block count. A hint can reach at most the next row in its own stream. Hardware can ignore these hints.

The generator checks representative address bounds. The [guard probe](check.cpp) compares all seven kernels with single-row evaluation over 288 guarded views, including unaligned data and short strips. Each kernel must match all 49,536 FP32 results byte for byte. Since a hint can skip a protected page without faulting, the [build](build.sh) also runs the guard probe with all 48 hint sites replaced by ordinary byte reads 63 bytes beyond each hinted address. Both executions must produce identical guard logs.

## Work and order

For each shape the [benchmark](bench.cpp) computes a single-row reference and prepares the activation once. It fills output memory with sentinel bytes, warms each kernel and checks the complete output. The same output check follows every timed interval. Input, weight and prepared activation mappings are read-only during evaluation. The clock covers kernel calls, excluding initialization and checks. Synthetic input generation starts from seed `0x98276bd5`.

A stream case traverses enough whole strips to reach at least 128 MiB of weights. The reuse case repeatedly traverses one 180 KiB strip for the same logical work as the corresponding stream case. Each interval processes `width / 256 × 144 × rows × strips × passes` logical weight bytes. Rates divide those bytes by median nanoseconds. These figures do not measure physical memory traffic.

The [TSV](timings.tsv) records width, rows per strip, strip count, pass count, round, slot, kernel and elapsed nanoseconds. Both indices start at zero. Each shape uses a 14-round Williams design. Every kernel occupies every slot twice. Each ordered pair of different neighbors occurs twice. The reference precedes each variant seven times and follows it seven times. Wins exclude ties.

The screening rule was chosen before measuring. A variant needs a geometric mean of at least 1.03× over the six streaming shapes, at least 56 wins in those 84 pairs, a geometric mean above 1× for both launch-order splits and no median below 0.97× on any of the seven shapes. Each mean gives every included shape equal weight. Comparisons use unrounded numbers. A pass warrants a separate model trial before changing the runtime.

## Offline replay

Use Python 3.11 or later from the repository root. With the original Git history, `--history` checks the [six source digests](sources.sha256) at the recorded revision and regenerates the assembly. Omit this option for a checkout without that history.

~~~bash
set -euo pipefail
d=results/desktop/avx512/q4-decode/four/prefetch
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_capture.py" -v
python3 -BS "$d/capture.py" --history
~~~

## Repeat on Linux

Use the [recorded source revision](https://github.com/simonsickle/llmcpu/tree/6921092a04e1c3d392a57fe09cf0db65779b24f1f571140df99420745b8a416b) with GNU C++, an AVX-512 VNNI CPU and an executable temporary directory. Set `d` to the absolute path to this archive. Choose one idle logical CPU available to the process. Keep the new output directory separate from this archive.

~~~bash
set -euo pipefail
w=$(mktemp -d)
cpu=0
taskset -c "$cpu" bash "$d/build.sh" "$w/native"
taskset -c "$cpu" bash "$d/run.sh" "$w/native" "$cpu"
python3 -BS "$d/capture.py" --native "$w/native" --write "$w/report" --history
python3 -BS "$w/report/capture.py" --history
~~~
