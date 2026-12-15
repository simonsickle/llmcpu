# GPT-OSS 20B with eight-row storage and mapped arithmetic

The comparison uses the same AVX-512 CPU server in both arms. Mapped weights are the control. The candidate packs the existing expert bytes in groups of eight rows while retaining the mapped dot-product order. Each timing result below has its own process pairs. All measured responses matched their controls.

**Keep ordinary mapping for fresh launches on this machine.** The x8 option took longer to return the first answer in every pair. The tables below separate this cost from the repeated requests.

* [oss49-time-128](raw/oss49-time-128.json) used 128 input and 32 output tokens. The median within-pair time ratio after the first token was **1.005× (2/4)**. The whole warm reply ratio was **1.001× (2/4)**. Median time from launch through the first reply was 9.61 → 16.08 s.
* [oss49-time-32-v3](raw/oss49-time-32-v3.json) used 32 input and 32 output tokens. The median within-pair time ratio after the first token was **1.050× (3/4)**. The whole warm reply ratio was **0.992× (2/4)**. Median time from launch through the first reply was 7.31 → 13.86 s. The separate median tail times point in the other direction (2.911 → 3.060 s). With so few process pairs, that disagreement makes the generation result uncertain.

A ratio below 1 means the candidate took longer. Treat these as local measurements on one Linux VM. The measured application includes attention, routing, sampling and prompt processing. A synthetic projection gain alone cannot predict a faster complete request. No GPU ran in this comparison.

## Numerical checks

The same 11.28 GiB file feeds an independent llama.cpp b13171 checker, an accelerated build using mapped weights and that build with the experimental x8 option. Each accepted comparison matches the exact input tokens, top IDs and SHA-256 of the FP32 bytes for every scored position. The last column marks an additional ordinary x8 comparison with its own published reference. It is a negative control for preserving mapped arithmetic.

| Report | Checker | Position count | FP32 values per arm | Routed calls checked | Packed control |
| --- | ---: | ---: | ---: | ---: | ---: |
| [oss49-full](raw/oss49-full.json) | 31721b44 | 456 | 91,696,128 | 648 | Yes |
| [oss49-history-128](raw/oss49-history-128.json) | 31721b44 | 31 | 6,233,728 | 2,304 | — |
| [oss49-history-32-v3](raw/oss49-history-32-v3.json) | 31721b44 | 31 | 6,233,728 | 2,304 | — |
| [oss49-step-v2](raw/oss49-step-v2.json) | 31721b44 | 16 | 3,217,408 | 1,224 | — |

Ordinary CPU_REPACK changed all 456 score vectors and 61 top IDs on the fixed-input run. Both original score fingerprints match the [independent layout check](../avx512/gpt-oss-20b-layouts.json). Repacking by itself changes the numerical path on this model. The candidate explicitly changes how those packed bytes are consumed.

A full probe requests every logit on each of nine input chunks. The step probe requests only the last prompt output and checks every subsequent singleton against a fixed continuation. A history probe replays the exact IDs delivered by a timed run and compares all scores on the subsequent greedy decisions. The first token comes from the prompt and is checked by delivered ID in that study. These workloads overlap.

**The first graph check correctly stopped the experiment when a trace disagreed with its expected shape.** Our initial rule expected a full-width final expert layer even on the 32-token prefix. The [original diagnostic](rejected/oss49-step.txt) found 23 full-width layers and one singleton. The [launch journal](rejected/oss49-step.rows) retained both controls but no candidate scores. This attempt is excluded. The [b13171 builder](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/models/openai-moe.cpp#L105-L131) gathers the requested rows before the last expert layer. The [checker](../../../tests/desktop_logits.cpp) requests only the final prefix row. The revised audit verifies the width and shared, shared, distinct activation order of each layer in sequence. A fresh run under that rule supplies the accepted evidence.

**The first server diagnostic stopped before timing.** The [rejected journal](rejected/oss49-time-32.rows) shows an extra two-token decode followed by the expected request. The [pinned server](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/tools/server/server-context.cpp#L1510) checks [sequence removal](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/common/common.cpp#L1592-L1635) on startup. The launcher normally skips this test on mapped GPT-OSS. Its repacked setting needs an explicit request. The corrected protocol requires the [verified KV shortcut](../../../src/desktop/startup.cpp) on both arms and excludes this failed diagnostic from all timings.

## Request timing

A separate instrumented server pass verifies every routed product before each study. Each timed process then serves one full warmup and the stated number of uncached repeats. Both layouts receive identical input token IDs. Neither caches the prompt nor uses drafts. Every generated ID and response text digest must match, including the warmup. The server independently records every delivered ID. Pair order alternates. A repeated measurement inside a process is never an extra pair.

Arrows point from the mapped build to the experimental x8 path in that same executable. Durations and rates are separate medians. Each speedup is the median of within-pair mapped time divided by candidate time. Parentheses count faster candidate pairs. For post-first-token throughput, divide the remaining output count by elapsed time from the first token to completion. CPU worker placement is fixed within each study.

| Report | Server | Input / output | Repeats | After first ID (IDs/s) | After first ID gain | Warm seconds | Warm gain | Check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [oss49-time-128](raw/oss49-time-128.json) | 3dae19c9 | 128 / 32 | 2 | 11.31 → 11.89 | 1.005× (2/4) | 5.61 → 5.49 | 1.001× (2/4) | History verified |
| [oss49-time-32-v3](raw/oss49-time-32-v3.json) | 3dae19c9 | 32 / 32 | 2 | 10.65 → 10.16 | 1.050× (3/4) | 3.86 → 4.24 | 0.992× (2/4) | History verified |

| Report | Ready (s) | Launch to first ID (s) | Launch to first reply (s) | Warm first ID (ms) | Warm prefill (ms) | Whole process (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [oss49-time-128](raw/oss49-time-128.json) | 0.38 → 9.17 | 6.40 → 13.24 | 9.61 → 16.08 | 2871 → 2781 | 2867 → 2777 | 21.05 → 27.31 |
| [oss49-time-32-v3](raw/oss49-time-32-v3.json) | 0.44 → 8.34 | 4.36 → 10.42 | 7.31 → 13.86 | 898 → 1161 | 896 → 1157 | 14.62 → 22.08 |

| Report | Warm client tail (s) | Server prediction (ms) | Setup gain | Launch to first ID gain | Launch to first reply gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| [oss49-time-128](raw/oss49-time-128.json) | 2.742 → 2.615 | 2743 → 2615 | 0.046× (0/4) | 0.523× (0/4) | 0.644× (0/4) |
| [oss49-time-32-v3](raw/oss49-time-32-v3.json) | 2.911 → 3.060 | 2913 → 3062 | 0.052× (0/4) | 0.377× (0/4) | 0.520× (0/4) |

The client tail runs from the first ID to end of stream. The server prediction timer is a separate measurement inside llama.cpp. Whole-process time includes setup, the warmup, all repeats and shutdown. Setup includes the pack on the candidate. The Linux page cache is allowed to vary. The file is read for hashing before the first launch, and the diagnostic process also touches the model. This is a fresh-process measurement with uncontrolled file residency.

| Report | Input IDs | Output IDs per reply | Timed processes | All output IDs | Output hash prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| [oss49-time-128](raw/oss49-time-128.json) | 128 | 32 | 8 | 768 | 4b05735f05b0e421 |
| [oss49-time-32-v3](raw/oss49-time-32-v3.json) | 32 | 32 | 8 | 768 | 6b2a24396857d55c |

The total counts every warmup and repeat on both arms within the timed processes. It excludes the extra graph-proof process. All replies in a report have identical ordered IDs and matching text hashes. Repetition does not increase the number of independent inputs.

## Memory and storage

| Report | Ready RSS (MiB) | Final RSS (MiB) | Largest peak (MiB) | Max repeat reads (MiB) | Max repeat major faults |
| --- | ---: | ---: | ---: | ---: | ---: |
| [oss49-time-128](raw/oss49-time-128.json) | 169 → 13360 | 10581 → 12458 | 10,583.3 → 13,538.2 | 0.0 → 15.8 | 0.0 → 3.0 |
| [oss49-time-32-v3](raw/oss49-time-32-v3.json) | 169 → 13309 | 10093 → 12733 | 10,094.3 → 13,533.7 | 0.0 → 79.8 | 0.0 → 7.0 |

Peak is the largest server high-water reading through the last reply. Process RSS omits some file cache charged to the guest. Max repeat reads and faults use the largest within-process sum across measured repeats. Each x8 server allocated 9,682.03 MiB in CPU_REPACK buffers. Inspect the [timing reports](raw/) for the before-launch resident page counts, anonymous and file-backed RSS and timing dispersion.

| Report | MiB read to first reply | MiB in repeats | Major at ready | Major to first reply | Major in repeats | Minor to first reply | Minor in repeats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [oss49-time-128](raw/oss49-time-128.json) | 7,450.5 → 9,512.5 | 0.0 → 0.0 | 1.0 → 171.5 | 295.0 → 510.5 | 0.0 → 0.0 | 217,089.5 → 2,779,420.0 | 347.5 → 31.0 |
| [oss49-time-32-v3](raw/oss49-time-32-v3.json) | 7,375.7 → 9,148.7 | 0.0 → 33.8 | 0.5 → 186.0 | 505.5 → 553.0 | 0.0 → 5.5 | 201,791.0 → 2,762,021.0 | 25.0 → 41.5 |

Paging entries are medians over processes. The first-reply readings include startup. Repeat counts are the sum of the measured request intervals in one process.

## Every pair in execution order

Each row represents one process. The two warm intervals are averages over that process’s repeats. First ID and first reply include setup.

| Run | Pair | Arm | Ready s | First ID s | First reply s | Warm tail s | Warm reply s | Peak MiB | Major faults through first reply | Major faults in repeats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [oss49-time-128](raw/oss49-time-128.json) | 1 | mapped | 0.354 | 5.362 | 8.472 | 2.722 | 5.654 | 10,580.7 | 258 | 0 |
| [oss49-time-128](raw/oss49-time-128.json) | 1 | candidate | 7.364 | 11.024 | 13.875 | 2.946 | 5.619 | 13,538.2 | 490 | 0 |
| [oss49-time-128](raw/oss49-time-128.json) | 2 | candidate | 9.367 | 13.365 | 15.842 | 2.469 | 5.358 | 13,514.5 | 574 | 3 |
| [oss49-time-128](raw/oss49-time-128.json) | 2 | mapped | 2.106 | 7.476 | 10.745 | 2.761 | 5.571 | 10,581.0 | 361 | 0 |
| [oss49-time-128](raw/oss49-time-128.json) | 3 | mapped | 0.327 | 3.176 | 5.923 | 2.322 | 4.769 | 10,581.0 | 138 | 0 |
| [oss49-time-128](raw/oss49-time-128.json) | 3 | candidate | 9.249 | 14.160 | 17.213 | 2.425 | 4.981 | 13,527.4 | 497 | 0 |
| [oss49-time-128](raw/oss49-time-128.json) | 4 | candidate | 9.095 | 13.116 | 16.327 | 2.760 | 6.133 | 13,465.0 | 524 | 0 |
| [oss49-time-128](raw/oss49-time-128.json) | 4 | mapped | 0.398 | 7.437 | 11.380 | 2.906 | 6.104 | 10,583.3 | 332 | 0 |
| [oss49-time-32-v3](raw/oss49-time-32-v3.json) | 1 | mapped | 0.562 | 4.414 | 7.410 | 2.852 | 3.710 | 10,094.3 | 493 | 0 |
| [oss49-time-32-v3](raw/oss49-time-32-v3.json) | 1 | candidate | 5.445 | 7.514 | 10.937 | 3.262 | 4.427 | 13,525.3 | 577 | 7 |
| [oss49-time-32-v3](raw/oss49-time-32-v3.json) | 2 | candidate | 8.755 | 11.048 | 14.081 | 2.278 | 3.156 | 13,533.7 | 536 | 6 |
| [oss49-time-32-v3](raw/oss49-time-32-v3.json) | 2 | mapped | 0.377 | 4.338 | 7.200 | 2.570 | 3.338 | 10,091.5 | 518 | 0 |
| [oss49-time-32-v3](raw/oss49-time-32-v3.json) | 3 | mapped | 0.489 | 1.449 | 4.017 | 3.466 | 4.404 | 10,091.7 | 117 | 0 |
| [oss49-time-32-v3](raw/oss49-time-32-v3.json) | 3 | candidate | 7.923 | 9.792 | 13.631 | 3.217 | 4.373 | 13,523.6 | 518 | 0 |
| [oss49-time-32-v3](raw/oss49-time-32-v3.json) | 4 | candidate | 9.825 | 12.093 | 15.756 | 2.903 | 4.105 | 13,426.0 | 570 | 5 |
| [oss49-time-32-v3](raw/oss49-time-32-v3.json) | 4 | mapped | 0.387 | 4.379 | 8.335 | 2.970 | 4.010 | 10,093.9 | 610 | 0 |

## Verification

The recorded host used AMD EPYC 9V74 80-Core Processor, Linux x86-64, 3 CPU workers on logical CPUs 0, 2, 4, mask `0x15` and zero GPU layers. The [manifest](manifest.json) binds each report to a specific build, model, source helpers, launch journal and reproduction command. Files keep the original paired samples and response hashes. The [graph controls and patch](graphs/README.md) identify the numerical kernel. See the [run protocol](protocol.md) for all prerequisites.

From this directory, the following checks use Python 3.11 or newer and need no model.

~~~sh
python3 -BS report.py
python3 -BS fixtures.py
python3 -BS test_runner.py
~~~
