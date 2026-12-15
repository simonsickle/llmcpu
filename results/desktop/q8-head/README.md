# AVX-512 Q8_0 output projection across 32 rows

**Keep the existing row-major output projection.** Packing 32 rows together won only **2 of 64 pairs** on the two full vocabulary matrices. Every full-size case lost in both launch orders by median time, even before packing. The two smaller, repeatedly reused matrices won all 64 pairs at **1.4026× to 2.0238×** after warmup. Their estimated payback ranged from 136 to 559 calls.

The [full tables](tables.md) include timings for each arm, order splits, first-touch costs and process memory. These are synthetic CPU graph measurements on a Linux AMD EPYC 9V74 VM. The experiment changes only its own executable. It makes no change to llmcpu dispatch or GGUF files.

## Full vocabulary results

Each entry is the median paired raw time divided by x32 time. Values below 1× favor the existing kernel. The [corrected pilot](pilot/raw.jsonl) used one input. The [reuse run](reuse/raw.jsonl) repeated that case and added two and four independent input columns. Consecutive tokens from a single autoregressive request depend on earlier outputs and cannot use those extra columns.

| Output shape | Pilot, 1 input | Reuse, 1 input | 2 inputs | 4 inputs | Additional copy | Setup across runs |
|---|---:|---:|---:|---:|---:|---:|
| 1,024 × 151,936 | 0.8935× | 0.6865× | 0.8108× | 0.7428× | 157.65 MiB | 217.2–218.0 ms |
| 2,880 × 201,088 | 0.8815× | 0.8711× | 0.8073× | 0.8203× | 586.82 MiB | 283.6–339.8 ms |

These dimensions come from earlier [Qwen3 0.6B](../avx512/profiles/qwen3-0.6b-cpu.json) and [GPT-OSS 20B](../avx512/profiles/gpt-oss-20b-mapped.json) profiles. The respective projections accounted for 20.1% and 17.3% of 32 profiled decode graphs. Here each graph runs one matrix operation on generated data. Actual weights, tokenization, other layers and sampling are outside this test.

The packer allocates and writes an additional copy of the matrix. Setup includes page faults, three packer threads and their joins. RSS grew by 157.65 MiB and 586.82 MiB on the full matrices. Both arms retain the copy during graph timing. [Measured RSS](tables.md#packing-and-first-touch) describes this benchmark process. Deployment memory with the raw path alone would require a separate run.

## What changed

The [packer](head.hpp) groups 32 output rows into a 1,088-byte block per 32 input elements. Each block contains 32 binary16 scales and 1,024 weight bytes. Inverting the top bit of each weight lets AVX-512 VNNI multiply unsigned weights by signed activations. Seeding each integer dot with −128 times the sum of four activation bytes cancels the offset. The [assembly](head.S) keeps the original eight FP32 partial sums per row, block order and final reduction order. With two inputs it reuses loaded weights across two independent vectors. Four inputs run two pairs.

The [benchmark](bench.cpp) wraps `llmcpu_dense_packed` at link time. Both arms run the same GGML graph and activation quantizer. The raw arm calls the installed CPU kernel. The x32 arm uses the additional copy. A fallback aborts the experiment. Every graph output is compared byte for byte with `stock_q8` outside the timer. The [direct checks](check.hpp) cover four rounding directions, guard pages, output padding, extreme scales and rejected inputs including a −128 activation.

Across the two corrected studies, **380,362,752 graph FP32 values** matched, counting repeated positions, both arms, preflights and warmups. Each study also checked 91,392 direct FP32 values and 840 declines without output writes. A fresh numerical check requires rerunning the executable. The offline audit verifies the recorded comparison counts and timing calculations.

## Timing controls

A [discarded pilot](invalid/README.md) moved the calling worker onto an occupied CPU. Its timings and payback estimates are excluded. The corrected packer starts three separate threads and checks that the caller’s affinity remains intact. All 64 preflights recorded GGML workers 0, 1 and 2 on logical CPUs 4, 0 and 2 respectively. Both arms check their current CPU on every subsequent dispatch.

Each shape and input count has eight pairs with alternating raw-first and x32-first order. Each arm warms twice and then times six calls alternating two input tensors. The clock covers activation conversion, worker scheduling and matrix products. [Pilot](pilot/summary.txt) and [reuse](reuse/summary.txt) summaries also show 32- and 512-call estimates. Ratios use comparisons within one pair. The raw time for the first full matrix varied appreciably between runs.

## Reproduce

Verify the archived inputs, raw records, per-run summaries, generated tables and checksums offline from the repository root with Python 3.11 or newer.

~~~sh
R=results/desktop/q8-head
python3 -BS "$R/report.py"
python3 -BS "$R/test_report.py"
(cd "$R" && sha256sum -c SHA256SUMS)
~~~

For fresh measurements use the [Linux x86-64 build](../../../DESKTOP.md#linux-x86-64) from llmcpu revision [567c6bc](https://github.com/simonsickle/llmcpu/commit/567c6bc0affd2f3d119ff825d5f53a2afa337cdfc2daf71ee19b6ce4a003b54a) with the pinned llama.cpp b13171 dependency. The [build script](build.sh) expects the static Release archives in `build/linux/llama/ggml/src`. Place this evidence directory at `results/desktop/q8-head` in that checkout. Use GCC, GNU binutils, AVX-512 VNNI, idle logical CPUs 0, 2 and 4, about 1.2 GiB of free RAM for the test process, and an executable temporary filesystem. No model download is needed.

~~~sh
set -eu
R=results/desktop/q8-head
out=$(mktemp -d /tmp/llmcpu-q8-head.XXXXXXXX)
TMPDIR=/tmp bash "$R/run.sh" "$out/pilot" 8 6 1
TMPDIR=/tmp bash "$R/run.sh" "$out/reuse" 8 6 4
python3 -BS "$R/report.py" --replay "$out" > "$out/tables.md"
printf '%s\n' "$out/tables.md"
~~~

The [runner](run.sh) records source hashes before compiling and checks them again after execution. It preserves the executable digest, direct checks, kernel trace, raw JSON Lines and summary for each fresh run. The paired reports require the same executable digest. A different build can produce a different digest from the archived one.
