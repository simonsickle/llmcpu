# Four weight streams for two Q4_K inputs

[Results](summary.md) · [1,008 intervals](timings.tsv) · [Build](receipt.json) · [Reference digests](check.log)

The [adjacent-row kernel](../summary.md) beat the original two-input product in 44 of 48 pairs when repeatedly reading one strip, but only 5 of 48 when streaming through fresh strips. This follow-up asks whether changing the order of weight reads can help with the larger working set.

A pair of inputs can share weights during speculative verification or when serving two questions. The experiment times synthetic projections on one Linux CPU with AVX-512 VNNI. A model trial would still need to establish how often this shape occurs and whether it improves response time.

## What changes

All six paths use the original Q4_K weights and the same two Q8_K inputs. For every 256 columns the packer prepares a 704-byte activation panel. Each timed interval includes packing once per strip, matrix products, output stores and loop overhead.

| Label | Weight traversal | Software prefetch |
| --- | --- | --- |
| `x1` | Original two-input kernel, one output row per call | None |
| `dual` | [Four adjacent rows](dual.inc) per group | None |
| `split` | [Four independent streams](split.inc) | None |
| `t0_2` | Four streams | T0, two blocks ahead |
| `t1_4` | Four streams | T1, four blocks ahead |
| `t1_6` | Four streams | T1, six blocks ahead |

For a 128-row strip, `dual` starts with rows 0, 1, 2 and 3. The split kernels start with 0, 32, 64 and 96, then move to 1, 33, 65 and 97. Each stream now reads consecutive weight bytes across row boundaries. The kernel writes each score at its original row index. Comparing `dual` with `split` includes the change in output stores. Comparing the hinted kernels with `split` includes the control flow that bounds the hints.

Each 144-byte block holds a 16-byte header and two 64-byte payloads. The hinted paths target both payloads in all four streams. A distance greater than the number of blocks per row disables all hints. In particular, `t1_6` takes the plain path at width 1,024. The last group in each strip always uses the plain path. Earlier groups have at least one full row remaining in each stream, so even a hint one row ahead stays within that stream.

## Checks

Hardware may ignore an invalid hint. The [build](build.sh) therefore produces a second assembly object that reads the last byte of every hinted payload, 63 bytes beyond its starting address. The [collector](capture.py) checks the traced instructions in both objects and their four linked programs. It verifies the hint addresses, fallback branches, panel and weight traversal, output stores and reduction order. It compares the packer and both original products with the earlier build's machine code and lookup tables. RIP-relative displacements are normalized after resolving the table contents.

The [guard test](check.cpp) places inputs and outputs in separate protected mappings. Both [normal](guard.log) and [diagnostic](touch-guard.log) runs check 805 cases with 34,824 scores per alternative against `x1`. These include all widths from one through 209 blocks at four and eight rows, selected alignments and larger row counts, extreme signed activation codes and positive and negative zero scales.

The [benchmark](bench.cpp) separately calculates expected FP32 scores with the single-input `llmcpu_q4raw_512` path on unpacked activations. The [normal](check.log) and [diagnostic](touch.log) runs must match the [twelve earlier reference digests](../check.log) and two additional digests from the same reference at shorter strip lengths. Every interval retains all outputs, including every repeated pass. Each destination must match the reference byte for byte. The FNV-1a digest over both output arrays must also match the untimed check. Initialization, comparison and hashing stay outside the clock.

## Measurements and decision

The first six cases stream distinct 128-row strips covering at least 64 MiB of weights at widths 1,024, 1,536, 2,560, 3,072, 8,960 and 9,728. Two more cases use 64-row strips at the widest two widths. The final six revisit one 128-row strip with the same number of projections as the corresponding stream. Logical weight rates count each 144-byte block once per projection, shared across both inputs. They can differ from physical memory bandwidth.

Each kernel runs once before timing. The tab-separated records give width, rows per strip, strip count, pass count, round, position, kernel, nanoseconds and output digest. Round and position start at zero. A six-round Williams design followed by the reversed sequences places each kernel in each position twice. Every ordered pair of distinct neighbors occurs twice within rounds.

Each comparison divides durations from the same round, then takes the median of twelve ratios per case. The two order columns use six pairs each. The main comparison uses `x1` as the numerator. The additional comparisons use the named control's own timings in the same round.

A new kernel qualifies for a separate model trial only when all four conditions hold.

* The geometric mean of the six original streaming medians exceeds 1.06×.
* The kernel beats `x1` in at least 48 of those 72 pairs. A tie earns no win.
* Both order-specific geometric means over those six cases exceed 1.02×.
* Every median across all fourteen cases reaches 0.97×.

The decision compares products of exact rational medians before any display rounding. The adjacent-row kernel remains a control.

## Replay offline

Run from the repository root with Python 3.11 or newer. The optional history check reconstructs the assembly translation unit from [23 pinned sources](sources.sha256) and verifies the earlier experiment's kernel and scores. Omit `--history` if the two Git revisions are unavailable.

~~~bash
set -euo pipefail
d=results/desktop/avx512/q4-decode/two/streams
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_capture.py" -v
python3 -BS "$d/capture.py" --history
~~~

## Repeat on Linux

Use a checkout with the original Git history, GNU C++, GNU binutils, an executable work directory and an idle logical CPU supporting AVX-512 VNNI. The build exports the recorded sources into a fresh directory. Only the normal benchmark runs under the clock.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/avx512/q4-decode/two/streams"
w=$(mktemp -d)
cpu=0
taskset -c "$cpu" bash "$d/build.sh" "$w/native"
bash "$d/run.sh" "$w/native" "$cpu"
python3 -BS "$d/capture.py" --native "$w/native" --write "$w/report" --history
python3 -BS "$w/report/test_capture.py" --objects "$w/native" -v
python3 -BS "$w/report/capture.py" --history
~~~
