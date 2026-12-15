# A second page check for GPT-OSS 20B

**More predicted weights were ready, but cold completions took longer in 11 of 18 pairs.** The median ratio for launch through completion was 0.924×. The first request alone, after startup, split 9/18 at 0.998×. The extra trigger remains a research experiment.

## What changed

The [existing predictor](../../read-ahead.md#loading-router-data-earlier) estimates which experts a later layer will need. It samples a 2 MiB window of the current layer’s second projection for the highest selected expert ID. If half or more of those pages are missing, the predictor can try to get useful work done while reads are pending. A different selected expert or a later projection may still be missing even when that sample is warm.

The experiment remembered the offset of the last complete 2 MiB down-projection window that had missing pages and received a successful demand hint. If the ordinary sample was mostly resident, the worker could recheck that window once with `mincore`. At least 256 missing 4 KiB pages qualified the layer for the same prediction procedure. The offset expired at the next routing decision. The trigger measures page availability. It cannot tell how long a computation would have waited.

Both timing arms used one experimental binary, the original GGUF layout, per-layer demand hints, early router data and next-layer advice. **I** uses the original trigger. **T** enables the extra check. Both keep the normal model routing, full computation and the same limits on predictions. Each layer can spend at most 25% of its ordinary advice volume and at most 16 MiB. The predictor backs off below 75% precision after at least eight forecasts in a graph.

## Paired timings

Three CPU workers ran on CPUs 0, 2 and 4 of an AMD EPYC 9V74 Linux VM. The launcher required AVX-512 VNNI traces for Q8_0 and MXFP4. Each server received the same raw prompt twice with prompt caching disabled, a 2,048-token context and eight fixed output IDs per request. The original trigger ran first in odd rounds, and the second check ran first in even rounds. All 36 cold launches had zero GGUF pages resident before startup. The separate no-drop comparison kept the OS page cache. All 96 requests matched their corresponding published [tiny](../oss-repeat-tiny.json), [short](../oss-repeat-short.json) or [code](../oss-repeat-code.json) output ID digest. Counts and logical expert bytes also matched. These checks do not identify every routed expert ID.

Each ratio divides I’s time by T’s time **within a pair**. Above 1× favors T. Each cell shows the median ratio and wins for T. Launch includes startup, tokenization and the first request. Request measures the first request alone. The “After first” columns measure the remaining seven IDs and completion overhead after the first ID arrives. Repeat is the second uncached request to the same server. The cold summary pools all 18 cold pairs without filtering.

| Prompt | Launch to first ID | Launch to finish | Request | After first | Repeat | Repeat after first |
|---|---:|---:|---:|---:|---:|---:|
| [The](tiny.json) | 0.755× (2/6) | 0.897× (2/6) | 1.111× (4/6) | 1.069× (4/6) | 0.981× (2/6) | 0.984× (1/6) |
| [Short question](short.json) | 0.962× (3/6) | 0.997× (3/6) | 0.999× (3/6) | 1.035× (4/6) | 1.071× (4/6) | 0.993× (3/6) |
| [Code](code.json) | 0.929× (2/6) | 0.927× (2/6) | 0.908× (2/6) | 0.986× (3/6) | 0.953× (1/6) | 0.919× (1/6) |
| **All cold** | **0.841× (7/18)** | **0.924× (7/18)** | **0.998× (9/18)** | **1.018× (11/18)** | **0.981× (7/18)** | **0.964× (5/18)** |
| [Short, no drop](warm.json) | 0.996× (3/6) | 0.989× (3/6) | 1.033× (4/6) | 0.978× (3/6) | 0.995× (3/6) | 0.947× (1/6) |

These are the median launch-to-finish times in seconds and **all individual paired ratios** for that metric. The [paired CSV](pairs.csv) also includes setup, first ID, both requests, the intervals after first ID, process counters and advice changes. Median times and medians of within-pair ratios can move in opposite directions.

| Prompt | I (s) | T (s) | 1 IT | 2 TI | 3 IT | 4 TI | 5 IT | 6 TI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| The | 2.361 | 2.705 | 0.923 | 0.870 | 1.350 | 0.732 | 0.519 | 1.253 |
| Short question | 2.746 | 3.103 | 1.486 | 0.631 | 1.647 | 0.645 | 1.159 | 0.834 |
| Code | 3.171 | 3.239 | 1.477 | 0.730 | 0.929 | 1.232 | 0.924 | 0.696 |
| Short, no drop | 1.881 | 1.915 | 1.626 | 1.143 | 0.842 | 0.973 | 1.005 | 0.961 |

The short question won all three cold comparisons in which T went second and lost all three in which it went first. Setup alone varied before the predictor ran, with a pooled cold median of 0.817× (7/18). The extra probe runs during computation, so the experiment cannot attribute the full launch difference to that code. The small gain after first ID did not carry through to the whole request. Repeats sent no expert hints in either arm.

The no-drop report started with 2,293,274 to 2,412,417 of 2,956,438 pages resident (77.6% to 81.6%). Only the first launch, I in round one, advised expert pages. It submitted seven predictions. The other eleven launches sent none, and T never ran its extra probe. The 1.626× first pair illustrates how different starting conditions can dominate the result.

## What reached memory

A prediction covers one 2 MiB window. “Needed” means the next layer selected the expert. “Ready” additionally requires all pages in the window to be resident before the next layer’s normal demand hints. Counts below sum the six first requests in each arm. The last two columns are medians of the paired changes T minus I in MiB. Expert advice adds ordinary layer hints and prediction windows, excluding startup router and dense hints. Process reads use Linux `read_bytes` through the first completion, including startup and other files. Neither measure establishes physical device traffic.

| Cold prompt | I sent / needed / ready | T sent / needed / ready | Extra probes / qualified | T windows from extra trigger / ready | Δ expert advice | Δ process reads |
|---|---:|---:|---:|---:|---:|---:|
| The | 777 / 743 / 741 | 1,182 / 1,128 / 1,122 | 477 / 433 | 402 / 384 | +10.07 | +6.00 |
| Short question | 1,050 / 1,026 / 1,023 | 1,134 / 1,110 / 1,107 | 193 / 187 | 110 / 106 | +6.02 | 0.00 |
| Code | 1,012 / 964 / 964 | 1,110 / 1,062 / 1,062 | 125 / 101 | 98 / 90 | +8.01 | 0.00 |
| **All cold** | **2,839 / 2,733 / 2,728** | **3,426 / 3,300 / 3,291** | **795 / 721** | **610 / 580** | **+9.01** | **0.00** |

The extra trigger accounted for 610 predictions. Of those, 580 (95.1%) were needed, and all 580 were ready. The two arms differed by **563** ready windows overall. Advice can change subsequent residency and the opportunities found by the original trigger. An additional ready window need not shorten a wait if the same pages would otherwise arrive before computation used them.

## Score checks

Each score run included ordinary mapping, per-layer demand and both prediction triggers in observation and issue modes. All six arms began with zero resident pages. The [16-step replay](decode.json) matched all **3,217,408** FP32 logits of the [published decode reference](../oss-active.json), including input, prefix and winning-token digests. The [456-position replay](full.json) matched all **91,696,128** FP32 logits and input and winning-token digests of the [published mixed-width reference](../oss-full.json). These checks are separate from the timing trials.

| Replay | Mode | Candidate windows | Needed | Ready | Expert advice (MiB) |
|---|---|---:|---:|---:|---:|
| 16 singletons | Observe I | 189 | 177 | 0 | 5,853.46 |
| | Observe T | 306 | 289 | 0 | 5,853.46 |
| | Issue I | 183 | 171 | 171 | 5,879.63 |
| | Issue T | 290 | 273 | 273 | 5,887.73 |
| 456 positions | Observe I | 211 | 203 | 0 | 10,338.44 |
| | Observe T | 364 | 352 | 0 | 10,338.44 |
| | Issue I | 198 | 190 | 188 | 10,362.58 |
| | Issue T | 360 | 348 | 348 | 10,378.68 |

Observation counted prospective windows without sending early hints. The active comparisons added 102 and 160 ready windows, respectively, at a cost of 8.10 and 16.10 MiB of additional expert advice. Only the separate issue-versus-issue pairs above measured latency.

The [reproduction notes](reproduction/README.md) include the isolated experimental patch, source fingerprints, commands and build digests. The [checksums](SHA256SUMS) cover the original six reports. The JSON key `median_paired_speedup_over_look37` refers to the original trigger in this experiment's binary. The earlier [four-way timing study](../../read-ahead.md#do-the-forecasts-reduce-latency) used a different executable and is outside these ratios.
