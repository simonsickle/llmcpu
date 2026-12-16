# Four Q4_K inputs on one AVX-512 worker

[Results](summary.md) · [Raw intervals](timings.tsv) · [Build receipt](receipt.json) · [Score checks](check.log)

[Two simultaneous requests](../two/streams/serve/summary.md) benefited from reading four separate streams of Q4_K weight rows. Four active slots present a different problem. There are twice as many input codes and twice as many scores per row. This experiment tests whether the same traversal can help when the kernel must fit more accumulators into 32 vector registers.

## Kernels

All three kernels read the same 144-byte blocks and use the existing 1,216-byte panel for four Q8_K activations per 256 columns. Each panel contains 1,024 bytes of input codes and three cache lines for sums and scales. Each interval includes panel preparation once per strip, weight processing, reduction and storing four output columns. No software prefetch is added.

| Label | Traversal | Integer dot product |
| --- | --- | --- |
| `x1` | [Original](../../../../../src/desktop/q4rows_512.inc), one row per call, then scatter four scores | Unsigned × signed byte dot products |
| `split` | [Four independent streams](quad.inc), direct stores | `vpdpbusd` followed by packing to signed words |
| `word` | [Four independent streams](word.inc), direct stores | `vpmaddubsw` followed by weighted word products |

For a strip of 128 rows, both candidates start with rows 0, 32, 64 and 96. Each stream advances to the next consecutive row. The kernel unpacks four headers at once. For each row it reuses the unpacked weights across two pairs of inputs, reading input codes from the prepared panel. Eight ZMM registers accumulate products and four accumulate minimum corrections. Each score retains eight floating-point product lanes and four minimum lanes.

The `split` loop computes four byte products per dword. Their sum fits a signed word because its magnitude cannot exceed 4 × 15 × 128 = 7,680. The `word` loop sums two products per signed word, so its saturating step is bounded by 3,840. Four scaled terms with six-bit scales give dword magnitudes up to 1,935,360. Adding two lanes reaches at most 3,870,720. These bounds keep the integer operations exact. Both loops retain the original FP32 reduction order.

## Correctness

The [guard checks](check.cpp) compare both the original and candidate kernels with independent single-input Q4_K products. Each path matched 80,016 scores across 686 cases. The test covers one to 121 blocks, the range that fits the 144 KiB worker buffer. It also varies row counts, alignments, scales and extreme input codes. Inputs and the four outputs have separate protected mappings.

The [benchmark](bench.cpp) generates two additional inputs independently. The first two keep the original random sequence. For each shape the FNV-1a digest over their reference scores must match the [earlier two-input values](../two/streams/check.log). The full four-column reference uses `llmcpu_q4raw_512`. Each pass through all 14 benchmark shapes checks 2,547,968 output scores per kernel. Every interval must match that reference byte for byte, including all repeated passes. Checking and hashing are outside the clock.

The [verifier](capture.py) uses the [earlier ELF reader and exact selection rule](../two/streams/capture.py). It resolves every referenced 64-byte table before normalizing the displacements. It compares instruction and table hashes across the assembly object, guard executable and benchmark. The original packer and row product are also checked against the [previously built model checker](../../../avx2/q4-shared/two/build.json).

## Timing and selection

The first six shapes stream at least 64 MiB of distinct weights, using 128-row strips at widths 1,024, 1,536, 2,560, 3,072, 8,960 and 9,728. Two additional cases use 64-row strips at the two largest widths. Six more cases revisit one 128-row strip as many times as the corresponding streaming case traverses distinct strips. Reported logical weight bytes count each block once across the four inputs.

Each kernel runs untimed before measurement. The twelve rounds use all six permutations twice. Each comparison divides the elapsed time for `x1` by the time for a candidate in the same round. A higher ratio favors the candidate. Both orders contain six observations. The [tab-separated records](timings.tsv) give width, strip height, strip count, passes, round, slot, kernel, elapsed nanoseconds and output digest. Rounds and slots start at zero.

For a model trial, a candidate must meet all four conditions.

* The geometric mean of the six original streaming medians exceeds 1.06×.
* At least 48 of the 72 streaming pairs favor the candidate. Ties do not count.
* Both order-specific geometric means exceed 1.02×.
* All 14 paired medians are at least 0.97×.

These are single-worker projections. A live server must also pay for scheduling, prompt processing, attention and other weight types.

## Verify the archive

From the repository root, use Python 3.11 or newer. Omit `--history` without the recorded Git revision. The checks do not require model files or AVX-512.

~~~bash
set -euo pipefail
d=results/desktop/avx512/q4-decode/four-inputs
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_capture.py" -v
python3 -BS "$d/capture.py" --history
~~~

## Repeat on Linux

Use GCC and GNU Binutils on an idle Linux x86-64 host with AVX-512 VNNI. Choose a logical CPU available to your process. The example uses CPU 1. The compiler and assembler can affect instruction bytes, so the verifier checks kernel identity before timing.

~~~bash
set -euo pipefail
d=results/desktop/avx512/q4-decode/four-inputs
w=$(mktemp -d)
cpu=1
taskset -c "$cpu" bash "$d/build.sh" "$w/native"
bash "$d/run.sh" "$w/native" "$cpu"
python3 -BS "$d/capture.py" --history --native "$w/native" --write "$w/results"
~~~
