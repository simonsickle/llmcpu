# Independent requests with the worker guard on the pinned CPU server

The reports cover the local Granite 3.0 1B A400M Q4_K_M and Qwen3 0.6B Q8_0 aliases. Each arm used one CPU server and an eight-request queue. A free slot took the next job while other users were still generating. The reference submitted requests one at a time. The ordered arm kept each prompt whole and grouped adjacent independent generation rows below position 256. Later tokens ran individually.

The [report map](raw-map.json) lists file names, byte sizes, SHA-256 digests, CPUs, model identities, and replay commands. Run each command from the repository root with the corresponding server build and a fresh output path. The server SHA-256 was `4b9ed4290036b9f5eb575ae6b0516a16c1a626872f1cd03f2d43da86cd166275`.

## Full score checks

The ordered arm matched all **1,025 generated positions** and **110,819,103 FP32 values** against its own single-user reference. The server hashed the full vocabulary’s FP32 scores with SHA-256 before sampling each response token, including the first token from the final prompt row. The counts include repeated cases under different configurations. Warmup and reset probes are excluded.

| Raw report | Workers | Slots | Context | Weights | Dispatch | IDs | FP32 values | Grouped IDs | Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [granite-mapped](raw/batch44-granite-mapped.json) | 3 | 4 | 256 | mapped | AVX-512 VNNI | 76 | 3,735,780 | 63 | 34 |
| [granite-cpu1](raw/batch44-granite-cpu1.json) | 1 | 4 | 256 | repack | AVX-512 VNNI | 76 | 3,735,780 | 63 | 32 |
| [granite-cpu2](raw/batch44-granite-cpu2.json) | 2 | 4 | 256 | repack | AVX-512 VNNI | 76 | 3,735,780 | 55 | 40 |
| [granite](raw/batch44-granite.json) | 3 | 4 | 256 | repack | AVX-512 VNNI | 76 | 3,735,780 | 62 | 33 |
| [granite-avx2](raw/batch44-granite-avx2.json) | 3 | 4 | 256 | repack | AVX2 restricted | 76 | 3,735,780 | 54 | 40 |
| [natural-granite](raw/batch44-natural-granite.json) | 3 | 4 | 256 | repack | AVX-512 VNNI | 57 | 2,801,835 | 40 | 29 |
| [q3-mapped](raw/batch44-q3-mapped.json) | 3 | 4 | 256 | mapped | AVX-512 VNNI | 76 | 11,547,136 | 59 | 35 |
| [q3-cpu1](raw/batch44-q3-cpu1.json) | 1 | 4 | 256 | repack | AVX-512 VNNI | 76 | 11,547,136 | 57 | 38 |
| [q3-cpu2](raw/batch44-q3-cpu2.json) | 2 | 4 | 256 | repack | AVX-512 VNNI | 76 | 11,547,136 | 58 | 35 |
| [q3](raw/batch44-q3.json) | 3 | 4 | 256 | repack | AVX-512 VNNI | 76 | 11,547,136 | 62 | 33 |
| [q3-avx2](raw/batch44-q3-avx2.json) | 3 | 4 | 256 | repack | AVX2 restricted | 76 | 11,547,136 | 58 | 36 |
| [q3-pressure](raw/batch44-q3-pressure.json) | 3 | 4 | 256 | repack | AVX-512 VNNI | 76 | 11,547,136 | 60 | 35 |
| [q3-boundary](raw/batch44-q3-boundary.json) | 3 | 4 | 512 | repack | AVX-512 VNNI | 76 | 11,547,136 | 42 | 51 |
| [natural-q3](raw/batch44-natural-q3.json) | 3 | 4 | 256 | repack | AVX-512 VNNI | 56 | 8,508,416 | 38 | 30 |

Each row uses the worker count shown for the entire model. Grouped IDs count positions actually processed in groups of two to four. Other calls cover whole prompts and singletons. An AVX-512 VNNI label requires an explicit kernel trace in the ordered arm of every round. Individual operations can use narrower vectors. AVX2 restricted disables VNNI and AVX-512 in software and requires a positive quantized AVX2 trace on this host.

Short trials use eight distinct public prompts. Pressure uses repeated text tokens. The four initial prompts together exceed one slot’s capacity. Boundary uses a 512-position context with two prompts of 252 and 257 tokens. Fixed trials ignore EOS for equal work.

Natural trials use the chat template and allow ordinary termination. The two arms agreed on visible responses, token IDs, stop reasons, and every score. There were 8 natural end-of-sequence stops in the ordered trials.

## Ordinary parallel batching

This control uses the original multi-slot scheduler in the same executable with the ordering policy disabled. The table counts differences from one-user results. Earlier changed winners can change later inputs. The final column includes only rows up to and including the first changed ID per request, when both histories were still identical.

| Raw report | Answers changed | IDs changed | Score rows changed | Changed on same history |
| --- | ---: | ---: | ---: | ---: |
| [granite-mapped](raw/batch44-granite-mapped.json) | 4 | 28 | 73 | 49 |
| [granite](raw/batch44-granite.json) | 4 | 35 | 64 | 31 |
| [q3-mapped](raw/batch44-q3-mapped.json) | 0 | 0 | 0 | 0 |
| [q3](raw/batch44-q3.json) | 0 | 0 | 0 | 0 |
| [q3-pressure](raw/batch44-q3-pressure.json) | 0 | 0 | 8 | 8 |
| [q3-boundary](raw/batch44-q3-boundary.json) | 0 | 0 | 14 | 14 |

A matching ID stream alone cannot establish bitwise scores. The recorded per-position ID differences are checked against the complete answer hashes. Score differences can be reconstructed directly from the stored per-row hashes.

## Weight layout matters

Each ordered test used the same weight layout as its one-user reference. Changing layouts can change the result. These comparisons use the single-user records on both sides, with identical prompt IDs and matching CPU settings.

| Repacked report | Mapped report | Answer streams changed | Score rows changed |
| --- | ---: | ---: | ---: |
| [granite](raw/batch44-granite.json) | [granite-mapped](raw/batch44-granite-mapped.json) | 4/8 | 76/76 |
| [q3](raw/batch44-q3.json) | [q3-mapped](raw/batch44-q3-mapped.json) | 0/8 | 0/76 |

## Queue throughput

Timing runs excluded startup, warmup, tokenization and reset probes. They disabled score hashing. Each measured request's complete delivered IDs were checked against the single-user reference. Where indicated, a separate full-score check used matching prompts, weight layout, executable, context, worker placement and dispatch. Rates and queue times are medians. Speedups are median paired wall-time ratios. Parentheses show faster pairs out of all rotations.

| Raw report | Rounds | IDs per round | Solo IDs/s | Ordered IDs/s | Ordered vs solo | Queue seconds, solo → ordered | Checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [time-granite](raw/batch44-time-granite.json) | 8 | 76 | 38.84 | 45.07 | 1.236× (7/8) | 1.957 → 1.686 | IDs + paired score run |
| [time-q3](raw/batch44-time-q3.json) | 8 | 76 | 24.35 | 35.20 | 1.493× (8/8) | 3.121 → 2.159 | IDs + paired score run |

## What a user waits for

The first token and request latency are measured from submission. Queue completion includes time waiting to be submitted. Times are seconds and run from solo to ordered. The first three time columns are medians over requests. The last column is a nearest-rank p95 over the same sample.

| Raw report | First token | Request latency | Queue completion | p95 completion |
| --- | ---: | ---: | ---: | ---: |
| [time-granite](raw/batch44-time-granite.json) | 0.104 → 0.246 | 0.237 → 0.717 | 1.075 → 1.275 | 1.978 → 1.748 |
| [time-q3](raw/batch44-time-q3.json) | 0.157 → 0.356 | 0.392 → 0.991 | 1.776 → 1.593 | 3.157 → 2.485 |

## Concurrent controls

Serial admits several clients and still runs one sequence per model call. Native uses ordinary parallel batching. We withhold a same-answer speedup whenever a control changes any delivered ID.

| Raw report | Serial IDs/s | Ordered vs serial | Native IDs/s | Ordered vs native | Native ID changes by round |
| --- | ---: | ---: | ---: | ---: | ---: |
| [time-granite](raw/batch44-time-granite.json) | 40.02 | 1.195× (6/8) | 42.86 | IDs differ | 28, 15, 33, 17, 29, 9, 20, 17 |
| [time-q3](raw/batch44-time-q3.json) | 24.13 | 1.420× (8/8) | 34.77 | 0.952× (3/8) | 0, 0, 0, 0, 0, 0, 0, 0 |

A faster queue can still make an individual interactive request wait longer. Compare first-token delay and per-request latency alongside throughput. No GPU comparison or speed on other processors follows from these trials.
