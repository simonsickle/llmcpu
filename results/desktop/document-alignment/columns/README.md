# Predicting a JSON column after one example

For four 12-row directory requests on Qwen3 0.6B Q8_0, the CPU verified the same answers in **55 target calls instead of 76**. Three answers contained the right values in order. All three were inline, despite a request for one string per line. The fourth omitted two team names. Direct greedy generation made the same errors.

## What changed

The [staff directory](replay/staff.csv) contains Name, City, Team and Desk columns. The user asks for one column, skipping the header. The JSON Schema specifies an array of strings. The ordinary source predictor can use the first column from the first row early, but it waits for three values before learning a skipped header or another column.

With `LLMCPU_COLUMN_PROBE=1` and `--draft schema`, the planner waits until the target writes the first string and the separator through the second opening quote. A unique match in the first two input rows locates the requested column. The planner can try the rest of the second value, the observed separator and the third value. It uses at most 15 IDs, retains the existing grammar prediction as an exact prefix and leaves the full row learner unchanged. A wrong guess stops at the first disagreement. Only the target advances the answer.

The same [server](receipts/binaries.sha256) ran direct, ordinary schema and schema with the probe on three Linux CPU workers pinned to logical CPUs 0, 2 and 4 of an AMD EPYC 9V74 VM. All arms used mapped weights, AVX-512 VNNI, a 2,048-token context, greedy decoding and natural stopping up to 256 IDs. Prompt reuse was disabled. Plain, object and single-column list controls ran in the proof. Tables below exclude those controls.

## Twelve rows on Qwen3 0.6B

[Raw proof](raw/12-proof-qwen3-0.6b.json.gz) · [Run transcript](raw/12-proof-qwen3-0.6b.log)

| Field | IDs | Schema calls | Probe calls | Saved | Trial accepted / offered | Ordered values | One per line and correct |
|---|---:|---:|---:|---:|---:|---|---|
| Name | 51 | 18 | 13 | 5 | 6 / 6 | Yes | No |
| City | 52 | 16 | 13 | 3 | 6 / 6 | Yes | No |
| Team | 45 | 18 | 13 | 5 | 7 / 7 | No | No |
| Desk | 77 | 24 | 16 | 8 | 10 / 10 | Yes | No |

The three exact arrays used 42 calls, down from 58. Team omitted Jade and Kite. All **225 delivered IDs and 34,185,600 FP32 values per arm** matched across the four questions. The server hashes each 151,936-entry vocabulary vector before sampling. The archive retains the hashes and token streams. Discarded score columns rose from 31 to 33. All 29 early guesses matched, but the later batches also changed, so the net saving was 21 calls.

In [four paired rounds](raw/12-time-qwen3-0.6b.log), the probe finished the four requests sooner every time. Summing each round's request times, the median went from 5.802 to 5.112 seconds. The median of the paired ratios was **1.146×**. On the three columns with correct ordered values it was 1.170×, also four wins. No response met the one-per-line requirement, so there is no timing estimate for fully compliant output. The [complete timing record](raw/12-time-qwen3-0.6b.json.gz) includes all four questions in each round.

## More rows and a second model

| Model and questions | Generated IDs | Matching FP32 values per arm | Schema calls | Probe calls | Ordered values | Correct with line breaks |
|---|---:|---:|---:|---:|---:|---:|
| [Qwen3 0.6B, 24 rows](raw/24-proof-qwen3-0.6b.json.gz) | 467 | 70,954,112 | 90 | 72 | 1/4 | 1/4 |
| [Qwen2.5 1.5B, 12 rows](raw/12-proof-qwen2.5-1.5b.json.gz) | 278 | 42,238,208 | 81 | 64 | 3/4 | 3/4 |

On the [longer input](raw/24-proof-qwen3-0.6b.log), Qwen3 accepted all 29 early guesses, but only Name was correct. On [the smaller table](raw/12-proof-qwen2.5-1.5b.log), Qwen2.5 got Name, Team and Desk right and missed City. In both comparisons direct decoding made the same mistakes. These checks measure score agreement and server calls. Only the twelve-row Qwen3 test above measures elapsed time.

## Reading the evidence

A call is a logged server batch that delivered at least one answer ID, including the final prompt evaluation. Each verification batch can also score guesses that the sampler later discards. Call counts alone cannot establish elapsed speed. The score runs use extra instrumentation. The separate timing protocol disables that instrumentation and compares the two schema modes, alternating arm order over four rounds. It measures a complete request in a warm process, including prompt processing and streaming. Each timed response must match its proof on IDs, visible text, finish reason, proposal counts and ordered verification events.

`values_ok` requires all strings in order and a natural stop. `strict_ok` also requires one string per line. Invalid answers remain in the raw data. The offline summary reports all four requests separately from both accuracy filters. These experiments do not compare CPU with GPU.

## Verify offline

From this directory, with Python 3.11 or newer, the [auditor](archive.py) reconstructs the questions, grades, target calls, delivered IDs and per-decision FP32 hash comparisons from the event logs. It checks the frozen [source identities](frozen.json), [raw record hashes](records.json) and [build receipts](receipts/build.log). It can compare the stored row hashes without a GGUF. Recomputing the float vectors requires another [model run](replay/README.md).

~~~sh
python3 -BS archive.py --partial
python3 -BS archive.py --partial --json
python3 -BS test_archive.py
~~~

The full gate `python3 -BS archive.py` requires three proofs and one timing report. Partial mode verifies the available subset and prints the record count. The [corruption tests](test_archive.py) cover missing tasks, altered scores, token delivery, labels, counts and timings. Until timing data is present the timing parser tests use an in-memory fixture with equal costs. No such costs enter the archive.
