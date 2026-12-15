# Reusing MXFP4 activation panels on AVX-512 CPUs

**A three-worker expert projection needed 12 panel preparations, down from 180.** The candidate keeps the mapped GGUF weights and GGML’s original queue. Each worker prepares one Q8_0 activation per eligible expert and reuses it across its 64-row tickets.

The synthetic timings were mixed. This snapshot does not establish a full-model speedup.

## What changed

GGML quantizes the activation and builds the expert list before the usual barrier. Each expert has 2,880 output rows split into 45 tickets. Normally each ticket prepares a panel in an 8,640-byte slot within the worker’s existing 144 KiB scratch allocation. A preparation writes 6,120 bytes of codes, corrections and scales. Reuse saves those repeated writes. Both paths still read the same weights and perform the same row products.

The [experimental patch](candidate.patch) targets the GPT-OSS 20B raw MXFP4 layout. It requires `LLMCPU_STOCK=0 LLMCPU_MX_PANEL=1` with AVX-512 VNNI. The worker discards the panel at the end of each selected expert, even when the next graph reuses the same input address. Each ticket still invokes the original four-row assembly kernel 16 times. The wider prompt path, exceptional signed bytes and unsupported layouts keep the existing execution path.

## Graph checks

The [wrapped oracle](check.cpp) compared **1,751,040 FP32 values** across **136 graphs** with GGML’s x86 row dot. Every value matched bit for bit. The [transcript](native.txt) records four preparations on one worker and twelve on three workers for both shared and four-slot input layouts. In both cases the new path handled all 180 tickets of a plain four-expert projection.

| Configuration | Graphs | FP32 values | Reused-panel tickets |
|---|---:|---:|---:|
| Panel enabled | 72 | 1,013,760 | 5,220 |
| Option absent | 8 | 92,160 | 0 |
| Panel disabled | 8 | 92,160 | 0 |
| Stock | 8 | 92,160 | 0 |
| AVX-512 disabled | 8 | 92,160 | 0 |
| 256-bit restriction | 8 | 92,160 | 0 |
| MXFP4 disabled | 8 | 92,160 | 0 |
| Pairing disabled | 8 | 92,160 | 0 |
| Explicit 64-row queue | 8 | 92,160 | 0 |

A zero in the final column means the new ticket function was bypassed. The recorded assembly counts are distinct from the number of tickets that use the prepared panel. The tests include changed input bytes at reused addresses, mixed signed-byte exceptions, padded views, repeated and missing expert IDs, projection scales, reference mode and wider inputs.

## Synthetic expert traffic

The [flow](raw/mxpanel51-flow.json) run used 8 fresh processes and 96 paired graph passes. The panel path won 50 pairs and 3 process medians. The median paired ratio was **0.9976×** with a median absolute deviation of 0.0202. Dividing total durations within each process and taking the median gave **1.0029×**.

Each pass used 72 GGML expert projections and touched 1,269,043,200 distinct weight bytes. Both arms shared the same mapped weights, activations and three-worker pool. Every pair compared 829,440 FP32 values and sampled 864 independent GGML row dots. Each process alternated which arm ran first. The starting arm reversed between processes.

| Process | Baseline ms | Reuse ms | Paired ratio | Baseline first | Reuse first | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 47.919 | 49.294 | 0.9773× | 1.0333× | 0.9625× | 4/12 |
| 2 | 46.924 | 45.741 | 1.0428× | 1.0396× | 1.0429× | 9/12 |
| 3 | 46.929 | 48.134 | 0.9774× | 0.9575× | 1.0394× | 5/12 |
| 4 | 47.458 | 47.004 | 0.9567× | 0.9382× | 1.0431× | 5/12 |
| 5 | 46.583 | 45.740 | 0.9956× | 0.9751× | 1.0031× | 6/12 |
| 6 | 34.895 | 34.569 | 1.0013× | 1.0093× | 1.0006× | 7/12 |
| 7 | 34.704 | 34.462 | 0.9995× | 1.0163× | 0.9808× | 6/12 |
| 8 | 38.414 | 37.815 | 1.0260× | 1.0280× | 1.0230× | 8/12 |

Durations are per-process medians. Ratios divide baseline time by time with reuse for each matched pair before taking medians. Values above one favor reuse. The test excludes model loading, attention, dense projections, sampling and streaming.

## GPT-OSS 20B score checks

The Linux VM reported AMD EPYC 9V74 80-Core Processor and used three workers on CPUs 0, 2, 4 with zero GPU layers. The memory limit was 16 GiB. Both accelerated arms used the same patched build and mapped GGUF. Only the candidate enabled panel reuse.

The independent b13171 CPU build, accelerated mapped control and panel candidate agreed on every input ID, top choice, per-position FP32 row hash and complete score-stream hash. Each row contains 201,088 vocabulary scores. The [protocol](protocol.md) explains the separate workloads.

| Workload | Positions | FP32 values per arm | Shared inputs | Four-slot inputs |
|---|---:|---:|---:|---:|
| [step](raw/mxpanel51-step.json) | 16 | 3,217,408 | 3,080 | 1,540 |
| [full](raw/mxpanel51-full.json) | 456 | 91,696,128 | 192 | 96 |

The last two columns count successful preparations traced by worker zero. Only singleton projections qualify. The full-score schedule contains one singleton chunk. When a prompt requests only the last output, b13171 crops the final feed-forward layer to one column. Subsequent single-token steps each have 24 eligible layers.

## Verification

The [build record](build.json) identifies the original source, patched tree, compiler, four executables and native guard. The [manifest](manifest.json) binds the results, helper sources and launch journals. The [protocol](protocol.md) explains reproduction, control settings and the [rejected initial fixture](rejected/traceback.txt). The fixture mixed checker-only and server markers. The strict audit rejected it before model measurement. The corrected test retains that rejection as a regression case.

Run the offline checks from this directory with Python 3.11 or newer.

~~~bash
python3 -BS report.py
python3 -BS test_report.py
python3 -BS fixtures.py
python3 -BS test_runner.py
~~~
