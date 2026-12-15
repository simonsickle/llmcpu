# Two-head attention for Qwen3 on a Linux CPU

The [probe](probe.cpp) tests 128-channel query heads on mapped Qwen3 0.6B Q8_0 and Qwen3 4B Instruct Q4_K_M weights. The per-head queries are FP32. The key and value caches use FP16. Each test runs on Linux guest CPU IDs 0, 2 and 4 with three pinned workers, a 4,096-token context, 256-token prefill chunks, no repacking and no GPU layers.

## Controls

A single statically linked executable wraps just the two-head key scoring and value accumulation entry points. Both implementations retain the ordinary CPU attention mask, online softmax recurrence, split boundaries and partial reductions. The controller isolates process-wide flags and requires the production grouped attention marker only in enabled launches.

| Process | Grouped KV | KV512 | Singleton replay |
| --- | --- | --- | --- |
| Plain | unset | unset | Existing ungrouped attention |
| Old | 1 | unset | Original two-head kernels |
| Wide | 1 | 1 | Original kernels followed by candidate kernels |
| Time | 1 | 1 | Paired original and candidate kernels, with dispatch audits before and after |

The [controller](run.py) expands the repository's fictional staff directory into fourteen branches, changing the fields across branches. The driver tokenizes the resulting text and uses the first 517, 2,048 or 3,584 IDs. These prefixes end inside the document. They measure score reproduction and decode costs without assessing answer quality. Each length uses sixteen one-token decode calls with greedy top IDs. No EOS stop is applied.

Each process fills the prefix in aligned chunks and reuses the same KV storage. Every repeated trial removes exactly the previous sixteen decode positions and checks both ends of the remaining KV interval. When moving from 517 to 2,048 the driver also removes the five-ID partial chunk before extending from position 512. Growing from 2,048 to 3,584 retains the entire earlier prompt. This yields the same chunk boundaries as a new process at each length.

The controller compares every finite FP32 vocabulary vector byte for byte, including the final prompt output and all sixteen decode outputs. It stores SHA-256 digests and the selected token IDs. A temporary in-memory file carries the original ungrouped bytes to both grouped processes. The independent b13171 checker sees each complete prompt and the sixteen exact input IDs, then recomputes all sixteen decode vectors using its ordinary context sizing. Its stream contains the prompt IDs, inputs, winners and FP32 arrays. The controller checks those bytes directly. The final prompt vector is covered by the local comparisons only.

For each audited decode, the probe requires the exact live key count and value count on the selected path. For a prefix of N tokens and a zero-based step i, that count per path is `(N+i+1) × layers × (query heads / 2)`. This gives 224 pairs per visible token on Qwen3 0.6B and 576 on Qwen3 4B. The latter has four query heads per KV head and therefore two pairs per KV head. A different width, fallback, masked padding or incomplete coverage cannot earn the expected candidate count.

## Timing

Timing requires the exact successful score report from the same driver, weights and build. At each prefix a pair starts with the original kernels (A) or the candidate (B). The first arms follow `A B B A B A A B`. The graph clock covers one native decode and its synchronization. Startup, prefill, token selection, checksums, full-array checks, state rollback and mode changes are outside the interval. Production traces and counters stay off in timed graphs. The probe uses counted warm-up trials in both modes before and after each set of eight pairs.

The paired ratio divides the original sixteen-graph total by the candidate total within each pair. A ratio above one favors the candidate. The report gives the median ratio, median absolute deviation, ratios by launch order and aggregate ratio for wall time and process CPU time. Timing concerns the two grouped paths only. The ungrouped process and the independent b13171 executable are numerical controls.

## Commands

Use the pinned Linux static libraries and upstream checker. The [build script](build.sh) checks the [source receipts](source.sha256) and [archive receipts](static.sha256) and copies the supplied kernel source into the new build directory before linking. From the repository root, set `study` to this directory and `wide` to the measured kernel source. Set `out` to a new location.

~~~bash
set -euo pipefail
bash "$study/build.sh" "$out" "$wide"
model=qwen3-0.6b
taskset -c 0,2,4 python3 -BuS "$study/run.py" check "$model" --work "$out" --out "$out/check.json"
taskset -c 0,2,4 python3 -BuS "$study/run.py" time "$model" --work "$out" --proof "$out/check.json" --out "$out/time.json"
python3 -BS "$study/run.py" audit "$out/check.json"
python3 -BS "$study/run.py" audit "$out/time.json" --proof "$out/check.json"
python3 -BS "$study/test_kv.py"
~~~

For a single length, add `--prefix 517`, `--prefix 2048` or `--prefix 3584` to the check command. The timing command inherits it. The larger checkpoint uses `qwen3-4b`. Use a new report path for every capture.
