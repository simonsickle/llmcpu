# Eight-stream prefetch for Q8_0 CPU decoding

[Results](summary.md) · [450 timed intervals](timings.tsv) · [Reference digests](check.log) · [Build receipt](receipt.json)

This Linux experiment compares the [mapped eight-row AVX-512 VNNI product](../../q8-rows.md) with four variants combining software prefetch and two-block loop unrolling on one logical CPU. It uses deterministic synthetic weights and activations. The figures describe the cost of these matrix products. They cannot establish generation speed on a whole model or a speedup over a GPU.

The [generator](generate.py) retains the original one-block loop as the x8 baseline. Each candidate unrolls the loop over two blocks and adds a prefetch instruction for each stream. **This comparison measures the combined change.** It cannot isolate the contribution of prefetch from the change in loop size and taken-branch pattern. Each variant issues one hint per weight stream for every pair of 34-byte Q8_0 blocks. The hint names give its kind, T0 or T1, and distance, eight or sixteen blocks. Hardware can ignore a hint. The last eight-row group in each strip always runs the original loop so that a hint reaching the following row stays within its stream.

## Checks and clocks

The [guard probe](check.cpp) checks FP32 results, memory bounds and the signed activation exception. A CPU can ignore even an invalid prefetch address. The [build](build.sh) therefore also assembles a diagnostic version in which an ordinary read touches the byte 63 bytes beyond each hint address. The checks must pass with both [hints](guard.log) and [ordinary reads](faulting.log). Disassembly checks the hint kinds, counts and addresses in the assembly objects and linked programs.

The [benchmark](bench.cpp) independently computes eight FP32 accumulation chains per row with the original reduction order. It fills all destination bytes with sentinels before each interval. Each kernel runs once before timing. After every interval the entire destination must match the reference byte for byte. A separate untimed invocation provides the reference digest for each shape. The recorded 64-bit FNV-1a digests cover the FP32 output bytes, including a separate output area for every repeated strip. Only panel preparation, the matrix product, row scatter and loop overhead fall inside the clock.

A stream run traverses whole strips totaling at least 64 MiB of weights. The 1,024 × 151,936 shape covers the full vocabulary projection. The three repeated-strip controls use one 128-row strip at each width, with enough passes to match the corresponding stream workload. Rates count logical weight bytes, computed as width divided by 32, times 34, rows per strip, strips and passes. Physical memory traffic can differ.

The tab-separated records give width, rows per strip, strip count, passes, round, slot, variant, elapsed nanoseconds and output digest. Round and slot indices start at zero. Each shape uses a ten-round Williams design. Every kernel occupies each slot twice and every ordered pair of distinct neighbors occurs twice. Each candidate runs before the original in five rounds and after it in five.

## Decision rule

Compare each hint with the original kernel in the same round. The numerator is the original duration. Wins exclude ties. The paired ratio for each shape is the median of its ten ratios. The two order columns use the five corresponding pairs apiece. The streaming table gives geometric means of the six shape medians, weighting all six equally.

A hint qualifies for a separate model trial only when the streaming mean exceeds 1.04×, it wins at least 40 of 60 streaming pairs, both order means exceed 1.02×, each streaming median reaches 0.985× and each repeated-strip median reaches 0.95×. The rule uses unrounded numbers.

## Offline replay

Use Python 3.11 or newer from the repository root. The optional `--history` check reads the [eight pinned files](sources.sha256) from the original Git revision and regenerates the assembly.

~~~bash
set -euo pipefail
d=results/desktop/q8-rows/prefetch
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_capture.py" -v
python3 -BS "$d/capture.py" --history
~~~

## Repeat on Linux

Use the [recorded source revision](https://github.com/simonsickle/llmcpu/tree/4d03b4ab4114f390ef38d9e6547fef741565fc7c6467e041dfa5835790ada62a), GNU C++, GNU binutils and an AVX-512 VNNI machine. Set `d` to the absolute path to this archive. Choose one available, idle logical CPU. Keep the output directory on an executable filesystem.

~~~bash
set -euo pipefail
w=$(mktemp -d)
cpu=0
taskset -c "$cpu" bash "$d/build.sh" "$w/native"
taskset -c "$cpu" bash "$d/run.sh" "$w/native" "$cpu"
python3 -BS "$d/capture.py" --native "$w/native" --write "$w/report" --history
python3 -BS "$w/report/test_capture.py" -v
python3 -BS "$w/report/capture.py" --history
~~~
