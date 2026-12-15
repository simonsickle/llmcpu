# Independent requests before the worker guard on the pinned CPU server

The reports cover the local Granite 3.0 1B A400M Q4_K_M and Qwen3 0.6B Q8_0 aliases. Each arm used one CPU server and an eight-request queue. A free slot took the next job while other users were still generating. The reference submitted requests one at a time. The ordered arm kept each prompt whole and grouped adjacent independent generation rows below position 256. Later tokens ran individually.

The [report map](raw-map.json) lists file names, byte sizes, SHA-256 digests, CPUs, model identities, and replay commands. Run each command from the repository root with the corresponding server build and a fresh output path. The server SHA-256 was `8cbc7778e883bf7137ff90c0026ce8e14f33fbb759402485705fd5d97e847422`.

## Full score checks

The ordered arm matched all **1,025 generated positions** and **110,819,103 FP32 values** against its own single-user reference. The server hashed the full vocabulary’s FP32 scores with SHA-256 before sampling each response token, including the first token from the final prompt row. The counts include repeated cases under different configurations. Warmup and reset probes are excluded.

| Raw report | Workers | Slots | Context | Weights | Dispatch | IDs | FP32 values | Grouped IDs | Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [granite-mapped](raw/slot43-granite-mapped.json) | 3 | 4 | 256 | mapped | AVX-512 VNNI | 76 | 3,735,780 | 59 | 35 |
| [granite-cpu1](raw/slot43-granite-cpu1.json) | 1 | 4 | 256 | repack | AVX-512 VNNI | 76 | 3,735,780 | 56 | 39 |
| [granite-cpu2](raw/slot43-granite-cpu2.json) | 2 | 4 | 256 | repack | AVX-512 VNNI | 76 | 3,735,780 | 56 | 39 |
| [granite](raw/slot43-granite.json) | 3 | 4 | 256 | repack | AVX-512 VNNI | 76 | 3,735,780 | 59 | 35 |
| [granite-avx2](raw/slot43-granite-avx2.json) | 3 | 4 | 256 | repack | AVX2 restricted | 76 | 3,735,780 | 61 | 35 |
| [natural-granite](raw/slot43-natural-granite.json) | 3 | 4 | 256 | repack | AVX-512 VNNI | 57 | 2,801,835 | 40 | 29 |
| [q3-mapped](raw/slot43-q3-mapped.json) | 3 | 4 | 256 | mapped | AVX-512 VNNI | 76 | 11,547,136 | 56 | 40 |
| [q3-cpu1](raw/slot43-q3-cpu1.json) | 1 | 4 | 256 | repack | AVX-512 VNNI | 76 | 11,547,136 | 58 | 35 |
| [q3-cpu2](raw/slot43-q3-cpu2.json) | 2 | 4 | 256 | repack | AVX-512 VNNI | 76 | 11,547,136 | 61 | 33 |
| [q3](raw/slot43-q3.json) | 3 | 4 | 256 | repack | AVX-512 VNNI | 76 | 11,547,136 | 62 | 33 |
| [q3-avx2](raw/slot43-q3-avx2.json) | 3 | 4 | 256 | repack | AVX2 restricted | 76 | 11,547,136 | 59 | 35 |
| [q3-pressure](raw/slot43-q3-pressure.json) | 3 | 4 | 256 | repack | AVX-512 VNNI | 76 | 11,547,136 | 62 | 33 |
| [q3-boundary](raw/slot43-q3-boundary.json) | 3 | 4 | 512 | repack | AVX-512 VNNI | 76 | 11,547,136 | 44 | 50 |
| [natural-q3](raw/slot43-natural-q3.json) | 3 | 4 | 256 | repack | AVX-512 VNNI | 56 | 8,508,416 | 41 | 27 |

Each row uses the worker count shown for the entire model. Grouped IDs count positions actually processed in groups of two to four. Other calls cover whole prompts and singletons. An AVX-512 VNNI label requires an explicit kernel trace in the ordered arm of every round. Individual operations can use narrower vectors. AVX2 restricted disables VNNI and AVX-512 in software and requires a positive quantized AVX2 trace on this host.

Short trials use eight distinct public prompts. Pressure uses repeated text tokens. The four initial prompts together exceed one slot’s capacity. Boundary uses a 512-position context with two prompts of 252 and 257 tokens. Fixed trials ignore EOS for equal work.

Natural trials use the chat template and allow ordinary termination. The two arms agreed on visible responses, token IDs, stop reasons, and every score. There were 8 natural end-of-sequence stops in the ordered trials.

## Ordinary parallel batching

This control uses the original multi-slot scheduler in the same executable with the ordering policy disabled. The table counts differences from one-user results. Earlier changed winners can change later inputs. The final column includes only rows up to and including the first changed ID per request, when both histories were still identical.

| Raw report | Answers changed | IDs changed | Score rows changed | Changed on same history |
| --- | ---: | ---: | ---: | ---: |
| [granite-mapped](raw/slot43-granite-mapped.json) | 3 | 17 | 72 | 58 |
| [granite](raw/slot43-granite.json) | 3 | 28 | 65 | 39 |
| [q3-mapped](raw/slot43-q3-mapped.json) | 0 | 0 | 0 | 0 |
| [q3](raw/slot43-q3.json) | 0 | 0 | 0 | 0 |
| [q3-pressure](raw/slot43-q3-pressure.json) | 0 | 0 | 21 | 21 |
| [q3-boundary](raw/slot43-q3-boundary.json) | 0 | 0 | 14 | 14 |

A matching ID stream alone cannot establish bitwise scores. The recorded per-position ID differences are checked against the complete answer hashes. Score differences can be reconstructed directly from the stored per-row hashes.

## Weight layout matters

Each ordered test used the same weight layout as its one-user reference. Changing layouts can change the result. These comparisons use the single-user records on both sides, with identical prompt IDs and matching CPU settings.

| Repacked report | Mapped report | Answer streams changed | Score rows changed |
| --- | ---: | ---: | ---: |
| [granite](raw/slot43-granite.json) | [granite-mapped](raw/slot43-granite-mapped.json) | 4/8 | 76/76 |
| [q3](raw/slot43-q3.json) | [q3-mapped](raw/slot43-q3-mapped.json) | 0/8 | 0/76 |

## Queue throughput

Timing runs excluded startup, warmup, tokenization and reset probes. They disabled score hashing. Each measured request's complete delivered IDs were checked against the single-user reference. Where indicated, a separate full-score check used matching prompts, weight layout, executable, context, worker placement and dispatch. Rates and queue times are medians. Speedups are median paired wall-time ratios. Parentheses show faster pairs out of all rotations.

| Raw report | Rounds | IDs per round | Solo IDs/s | Ordered IDs/s | Ordered vs solo | Queue seconds, solo → ordered | Checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [time-granite](raw/slot43-time-granite.json) | 4 | 76 | 36.75 | 45.06 | 1.233× (4/4) | 2.073 → 1.687 | IDs + paired score run |
| [time-q3](raw/slot43-time-q3.json) | 4 | 76 | 22.14 | 30.60 | 1.411× (4/4) | 3.445 → 2.485 | IDs + paired score run |

## What a user waits for

The first token and request latency are measured from submission. Queue completion includes time waiting to be submitted. Times are seconds and run from solo to ordered. The first three time columns are medians over requests. The last column is a nearest-rank p95 over the same sample.

| Raw report | First token | Request latency | Queue completion | p95 completion |
| --- | ---: | ---: | ---: | ---: |
| [time-granite](raw/slot43-time-granite.json) | 0.115 → 0.238 | 0.260 → 0.759 | 1.199 → 1.329 | 2.179 → 1.695 |
| [time-q3](raw/slot43-time-q3.json) | 0.165 → 0.390 | 0.456 → 1.121 | 2.106 → 2.026 | 4.028 → 3.012 |

## Concurrent controls

Serial admits several clients and still runs one sequence per model call. Native uses ordinary parallel batching. We withhold a same-answer speedup whenever a control changes any delivered ID.

| Raw report | Serial IDs/s | Ordered vs serial | Native IDs/s | Ordered vs native | Native ID changes by round |
| --- | ---: | ---: | ---: | ---: | ---: |
| [time-granite](raw/slot43-time-granite.json) | 36.63 | 1.234× (4/4) | 43.40 | IDs differ | 28, 28, 29, 18 |
| [time-q3](raw/slot43-time-q3.json) | 20.22 | 1.374× (4/4) | 30.51 | 1.041× (3/4) | 0, 0, 0, 0 |

A faster queue can still make an individual interactive request wait longer. Compare first-token delay and per-request latency alongside throughput. No GPU comparison or speed on other processors follows from these trials.
