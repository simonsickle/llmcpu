# Projecting two inputs together on AVX-512 VNNI

[Results](summary.md) · [192 intervals](timings.tsv) · [Reference scores](check.log) · [Build](receipt.json)

Two input vectors can use the same matrix during a speculative verification step or when two questions run together. This Linux experiment measures the Q4_K projection for that pair on one logical CPU. It uses synthetic data. It does not measure an entire model, speculative acceptance, request latency or GPU performance.

## Two ways to produce the same scores

Both paths call the original `llmcpu_q4rows_pack2` once per strip of 128 contiguous rows. For every 256 input columns the packer combines two Q8_K blocks into a 704-byte panel. The weights stay in their original 144-byte Q4_K blocks.

* **A, `x1`**, calls the [existing two-input product](../../../../../src/desktop/q4rows_512.inc) once per weight row. It copies two FP32 scores from temporary storage into the two output arrays, as in the [row dispatcher](../../../../../src/desktop/q4rows_512.hpp).
* **B, `dual`**, calls the [experimental kernel](dual.inc) once per strip. It decodes four headers together, reuses the panel codes across those rows and writes four consecutive scores to each output. Each score retains the same eight product lanes and four minimum lanes, accumulated in the original block order.

The new entry requires at least one block, tightly packed weight rows and a positive row count divisible by four. It has two independent output pointers. The test combines changes to header decoding, panel reuse, function calls and output stores. It cannot attribute a timing difference to any one of them.

## Verification

The [guard test](check.cpp) compares both output arrays byte for byte with A. It checks every width from 1 through 209 blocks fitting the 144 KiB panel workspace, plus selected row counts, alignments and extreme activations. It exercises signed zeros and Q8_K codes including −128 and 127. Guarded mappings, read-only inputs and padding checks protect the buffers. The [guard log](guard.log) must show a pass.

The [collector](capture.py) compares the machine code for the packer and both products in the assembly object and the two executables after normalizing RIP-relative table displacements. It checks VNNI instruction counts and the four-row kernel's weight, panel and output addresses. Each row reads one 16-byte header followed by two 64-byte code regions. The panel loads stay inside 704 bytes. The two output stores each cover 16 bytes.

The [benchmark](bench.cpp) also computes every expected score with the independent single-input `llmcpu_q4raw_512` path, which takes unpacked activations. Each arm runs once before timing. Every interval includes panel preparation, product, output stores and loop overhead. Destination initialization, bytewise comparisons and hashing occur outside the clock. A separate untimed run records a 64-bit FNV-1a digest over the full FP32 output bytes for each case. Repeats have their own destination storage. Every recorded digest must match the untimed check.

## Work and decision rule

The six streaming cases use widths 1,024, 1,536, 2,560, 3,072, 8,960 and 9,728. Each visits enough distinct strips to cover at least 64 MiB. Each repeated case uses one strip for the same total number of projections. Logical weight bytes count each block once per projection, shared across both inputs. Rates divide this count by the median duration and may differ from physical memory bandwidth.

Each tab-separated row records width, rows per strip, strip count, pass count, round, position, arm, nanoseconds and digest. Rounds and positions start at zero. Each case runs eight pairs in AB, BA, BA, AB, BA, AB, AB, BA order. The paired ratio is the median of the eight A/B durations. The order columns take the medians of the four pairs in each order.

B qualifies for a separate model trial only if all four conditions hold.

* The geometric mean of the six streaming medians exceeds 1.06×.
* B wins at least 32 of the 48 streaming pairs. Ties earn no credit.
* The geometric mean of the six streaming medians for each order exceeds 1.02×.
* Every median across the twelve streaming and repeated cases reaches 0.97×.

The decision uses exact fractions before rounding for display.

## Replay offline

From the repository root, use Python 3.11 or newer. Omit `--history` if the original Git revision is unavailable. With history, replay checks all [23 source digests](sources.sha256) and reconstructs the assembly translation unit.

~~~bash
set -euo pipefail
d=results/desktop/avx512/q4-decode/two
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_capture.py" -v
python3 -BS "$d/capture.py" --history
~~~

## Repeat on Linux

Use an AVX-512 VNNI machine, GNU C++, GNU binutils and an executable work directory. Choose one idle logical CPU. The build inserts the candidate after the existing Q4_K row assembly and reserves storage for the half conversion table referenced by unrelated kernels. The measured products use hardware conversion.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/avx512/q4-decode/two"
w=$(mktemp -d)
cpu=0
base=5ac4d89ba567576132498cd715f28df8bd71fbcc672a9775ea2f351d939189d1
git archive "$base" src/desktop | tar -x -C "$w"
(cd "$w" && taskset -c "$cpu" bash "$d/build.sh" "$w/native")
bash "$d/run.sh" "$w/native" "$cpu"
python3 -BS "$d/capture.py" --native "$w/native" --write "$w/report" --history
python3 -BS "$w/report/test_capture.py" -v
python3 -BS "$w/report/capture.py" --history
~~~
