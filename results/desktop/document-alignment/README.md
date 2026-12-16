# Keeping a CPU document checkpoint aligned with the original answer

A Qwen3 0.6B CPU run changed its first generated token when we saved all 355 common prompt tokens. Saving 256 recovered the original answer. On the 24-row directory, **all four modes matched on 467 delivered IDs and 70,954,112 FP32 scores per mode**. Only one of four questions had the right answer. On the 12-row directory, the same four modes matched on 225 IDs and 34,185,600 scores, with three correct answers. **Both full studies failed the extraction requirement.**

The [full evidence](evidence.md) includes passing and failing controls. These experiments measure model decisions, verified proposals and reuse. They do not measure wall time.

In a [separate schema experiment](columns/README.md), a new probe predicted part of a JSON array as soon as the model had written one value and the next opening quote. On the four short requests the target accepted all 29 early guesses. The total number of calls that delivered answer tokens fell from 76 to 55. All 225 output IDs and 34,185,600 scores per mode matched direct decoding. Three arrays contained exactly the requested values, and none used the requested one-string-per-line format. The [replay instructions](columns/replay/README.md) use a separate build.

Keeping the same predictor in both arms, the [single-slot test](resident/README.md) processed 444 prompt tokens with partial reuse and 972 with fresh prompts. The four-question queue took 3.95 seconds versus 5.38 seconds, a median paired speedup of 1.39× with four wins. All four responses stayed identical, including the Team omission and the formatting errors. The [controls](resident/summary.md) repeat the score checks with AVX-512 and VNNI disabled and test an edited document, a token limit and a plain request.

On the [24-row directory](resident/summary.md), each of the four questions led one round. Whole blocks needed 3,424 prompt evaluations across the 16 requests. Partial reuse needed 2,464. Both matched the direct reference at every scored position. Only the four repetitions of Name had all the requested values in order.

On the [11-entry GGUF registry](resident/summary.md), four requests needed 2,792 prompt evaluations with fresh prompts, 1,256 with whole blocks and 920 with partial reuse. Source proposals cut target calls from 661 to 338, with 323 of 339 proposed tokens accepted. Each arm matched all 661 output tokens and 100,429,696 FP32 scores. All paths got Filename and Bytes right and missed Alias and Repository.

In [four timed pairs per dataset](resident/summary.md), partial reuse finished sooner than whole blocks in every pair. Both sides used the same schema and column predictor. The median paired speedups were **1.041× on the 24-row directory** and **1.083× on the registry**. The sum of the four waits for first output improved by 1.256× and 1.201× respectively. The comparison includes the first uncached request and all incorrect answers. It excludes server startup.

## What was checked

The [synthetic staff directory](staff.csv) has four columns and 24 rows. Each independent prompt asks for one column, preserving spelling and order, as a JSON array of strings. The schema supplies the type only. Every answer uses the same Qwen3 0.6B Q8_0 model, mapped original weights, three CPU workers on Linux, a 2,048-token context and a limit of 256 output tokens. The bundled b13171 server runs a single slot with temperature zero. We rotate the four modes so each occupies every launch position once.

| Mode | Checkpoint | Generation |
|---|---|---|
| Direct | None | Direct schema-constrained greedy |
| Cache | First save, then disk restore | Direct schema-constrained greedy |
| Schema | None | Target-verified grammar and source proposals |
| Combined | First save, then disk restore | Target-verified grammar and source proposals |

We compare three outcomes separately.

* **FP32 score equality** means all 151,936 raw vocabulary scores at every comparable decision have the same SHA-256. The two observation points in the dual-probe runs inspect the same model computation. One reads the server’s logical batch, the other the actual microbatch before sampling. Each position must agree, including columns the sampler later discarded. Across different modes, compare only committed decisions while their prior token histories are the same.
* **Output equality** covers every delivered ID, the visible text digest and finish reason. A fresh process may sample one ID during the zero-budget prefix setup. It has its own recorded boundary and is excluded from the answer.
* **Task correctness** requires a natural stop and exactly the ordered values from the requested column. The offline check recomputes the expected array digest from the public file. The original collector graded the actual parsed text and retained the normalized answer digest, the visible text digest and the numeric token stream. The normalized digest does not replace either output equality check.

## Four questions about 24 rows

The [24-row run](runs/roster45-both-full.json) used 406 prompt tokens for every field. The two checkpoint modes each prepared a 256-token state on Name and then restored it on City, Team and Desk. Each state used 29,364,948 bytes. The table counts target server batches that produced answer IDs. Preparation is separate.

| Column | Delivered IDs per mode | Same full scores | Direct batches | Schema batches | Accepted / offered | Exact ordered answer |
|---|---:|---|---:|---:|---:|---|
| Name | 121 | Yes | 121 | 19 | 102 / 102 | Yes, all 24 |
| City | 95 | Yes | 95 | 23 | 72 / 89 | No, omitted Oakland at row 13 |
| Team | 115 | Yes | 115 | 22 | 93 / 97 | No, omitted Lake at row 12 |
| Desk | 136 | Yes | 136 | 26 | 110 / 125 | No, returned only the first 19 |

Both direct paths took 467 answer batches. Both proposal paths took 90 and accepted 377 of 413 proposals. Each evaluated 36 additional columns on uncommitted branches. Per-batch work varies. These counts alone cannot establish elapsed speedup or physical memory traffic. All four modes made the same extraction errors. The [earlier unaligned control](runs/diagnosis44-original.json) also made those three errors.

The [Name-only native test](runs/roster45-name.json) and [dual check](runs/roster45-both-name.json) each matched all 18,384,256 scores for the 121 decisions, including a successful first save and in-process reuse. Name-only runs do not exercise a later disk restore. They repeat the first question of the larger study.

## Four questions about 12 rows

The [dual-probe study](runs/roster45-both-short.json) and [portable native replay](runs/short-replay.json) used the first 12 entries of the same directory. Every input had 243 tokens. The checkpoint modes saved 128 of 192 common tokens on Name and restored the 14,682,836-byte state for each subsequent question. Each of the two studies used 16 independent launches.

| Column | Delivered IDs per mode | Same full scores | Direct batches | Schema batches | Accepted / offered | Exact ordered answer |
|---|---:|---|---:|---:|---:|---|
| Name | 51 | Yes | 51 | 18 | 33 / 41 | Yes, all 12 |
| City | 52 | Yes | 52 | 16 | 36 / 42 | Yes, all 12 |
| Team | 45 | Yes | 45 | 18 | 27 / 38 | No, omitted Jade and Kite at rows 10 and 11 |
| Desk | 77 | Yes | 77 | 24 | 53 / 59 | Yes, all 12 |

**Numerical identity passed.** The portable replay reproduced every recorded logical output row from the other build, including the 31 uncommitted columns in each proposal mode. Both proposal modes used 76 answer batches and accepted 149 of 180 offers.

**Extraction failed.** All four modes stopped naturally after returning the same ten Team values. The normalized digest matches the requested column with precisely Jade and Kite removed. The model made this error in direct generation as well as in each accelerated mode. The separate [12-row Name control](runs/roster45-short-name.json) covers 51 IDs and 7,748,736 scores per mode. It tests the initial save and cannot establish accuracy on other fields.

The [timing protocol](timing.md) is limited to the originally selected Name and City requests on 12 rows and a separate Name request on 24 rows. The wrong Team responses and the other all-field results stay in the archive.

## Why the original boundary failed

On the [negative control](runs/roster45-both-baseline-name.json), the complete prompt and the 355-token prefix generated the same ordered values. The direct response used indentation and the cached response used a single line. Their first ID and first raw vocabulary vector already disagreed. Later steps then had different histories.

| Prompt processing | Score for ID 9640 | Score for ID 73594 | First ID | Delivered IDs |
|---|---:|---:|---:|---:|
| 406 together | 29.324326 | 29.242104 | 9640 | 121 |
| 355 then 51 | 29.275522 | 29.295765 | 73594 | 99 |
| 256 then 150 | 29.324326 | 29.242104 | 9640 | 121 |

The [slot controls](runs/diagnosis44-slots.json) isolate the split. An empty cache-enabled process and full recomputation after setup reproduced the original 121 IDs. RAM-only prefix preparation, a new save and a fresh process restoring the file all reproduced the same 99 IDs. The [cut controls](runs/diagnosis44-cuts.json) found that 352 plus 54 still changed the answer. Both 320 plus 86 and 256 plus 150 recovered the original IDs. The explicit 256-token microbatch had its own direct control.

In [b13171](https://github.com/ggml-org/llama.cpp/tree/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cpu), `common.h` sets the CPU flash-attention query tile width to 64. In `ops.cpp`, the eligible tiled prompt path requires at least that many query rows. This threshold fits the results. The trials changed graph width and did not independently force just that kernel.

The aligned study rounds the common prefix down to a multiple of 128 on this fixture. That produces a 256-token cut on 24 rows and a 128-token cut on 12 rows. This is a controlled experiment. Other document lengths, question boundaries, microbatches and model families can require a different split.

## Verify and reproduce

The [manifest](manifest.json) pins the fixture and each original report, including its expected strict outcome. Run the offline [auditor](audit.py) from this directory with Python 3.11 or later.

~~~sh
python3 -BS audit.py
python3 -BS test_audit.py
python3 -BS check_short.py
python3 -BS test_time.py
python3 -BS audit.py runs/roster45-both-name.json
~~~

Without arguments the auditor checks the integrity and recorded outcome of the entire archive. Every failed comparison is printed as FAIL. With a named report it exits 0 for strict success, 1 for an intact failed experiment or 2 for invalid evidence. For example, `python3 -BS audit.py runs/roster45-both-full.json` must exit 1 even though every FP32 row matches.

The [reproduction instructions](reproduction/README.md) give the exact input construction, build requirements, archived hashes, [native runner](slot_scores.py) and optional context hook. The launcher changes belong in an isolated research copy. They do not enable the new checkpoint combination in a normal installation.
