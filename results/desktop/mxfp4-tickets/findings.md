# MXFP4 graph measurements

**Partial archive.** 6 of 17 reports passed. Missing cases include `pair0`, `pair4`, `pair1-rotate`, `pair2-rotate`, `observed8`, `observed16`, `observed24`, `observed32`, `observed40`, `observed48`, `observed56`.

The workers checked **1,920,983,040 FP32 values** across 1,284 graph executions. The 720 timed graphs account for 1,074,954,240 of those values. Checks repeat the same two activation sets. Each comparison is bitwise against GGML’s row dot.

These times cover synthetic expert projection graphs. Observed cases combine two singleton expert masks. A separate grouped decode can choose different experts. See the [method and limitations](README.md) before interpreting ratios.

## Coverage

| Probe graphs | Sweep checks | Warm-ups | Timed graphs | Probe schedule calls | Probe panel prepares |
| --- | ---: | ---: | ---: | ---: | ---: |
| 144 | 60 | 360 | 720 | 31,104 | 1,630,800 |

Shared counts expert IDs selected by both inputs, summed across 24 layers. The histogram counts layers with 0, 1, 2, 3 or 4 shared experts. MiB measures initialized matrix payload. The two panel columns count preparations per graph in the separate probe process.

| Case | Shared | Layer histogram | MiB | Default panels | 64 panels | FP32 checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [probe](raw/tickets53-probe.json) | 72 | 0/0/0/24/0 | 1512.82 | 45,360 | 16,200 | 39,813,120 |
| [single](raw/tickets53-single.json) | — | — | 1210.25 | 12,960 | 12,960 | 209,018,880 |
| [pair3](raw/tickets53-pair3.json) | 72 | 0/0/0/24/0 | 1512.82 | 45,360 | 16,200 | 418,037,760 |
| [pair3-last](raw/tickets53-pair3-last.json) | 72 | 0/0/0/24/0 | 1512.82 | 45,360 | 16,200 | 418,037,760 |
| [pair3-rotate](raw/tickets53-pair3-rotate.json) | 72 | 0/0/0/24/0 | 1512.82 | 45,360 | 16,200 | 418,037,760 |
| [observed0](raw/tickets53-observed0.json) | 28 | 5/12/5/2/0 | 2067.52 | 33,480 | 22,140 | 418,037,760 |

## Holding expert overlap fixed

In each of the three pair3 cases, the two inputs share three of four experts in every layer. The shared IDs appear first, last or in rotating positions. The preparation count for each width stays fixed. Across these three sweeps, explicit 64 was faster than the default in **17/18 rounds**, with a median ratio of **1.192×**. Compare larger widths with explicit 64 to keep the queue implementation fixed.

| Width vs 64 | First | Last | Rotate |
| --- | ---: | ---: | ---: |
| 160 | 1.041× | 1.052× | 0.910× |
| 320 | 1.011× | 1.087× | 0.917× |
| 480 | 0.975× | 1.076× | 1.058× |
| 960 | 1.001× | 1.068× | 1.118× |

Placement changes which ranks see the generated matrices. These cases do not isolate an ordering cost from the resulting memory access pattern.

## Graph time in milliseconds

The median of four timed executions gives each width’s time in a round. Each cell below is the median of those six round times. [All four samples](samples.csv) are retained for every position.

| Case | 0 default | 64 | 160 | 320 | 480 | 960 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [single](raw/tickets53-single.json) | 40.013 | 41.266 | 43.948 | 41.136 | 34.790 | 39.923 |
| [pair3](raw/tickets53-pair3.json) | 80.752 | 67.676 | 63.719 | 64.849 | 71.001 | 68.804 |
| [pair3-last](raw/tickets53-pair3-last.json) | 75.486 | 67.824 | 65.456 | 63.851 | 63.354 | 62.865 |
| [pair3-rotate](raw/tickets53-pair3-rotate.json) | 65.407 | 57.420 | 63.706 | 66.235 | 52.264 | 50.499 |
| [observed0](raw/tickets53-observed0.json) | 77.048 | 71.946 | 71.352 | 65.762 | 61.095 | 58.742 |

## Compared with the default queue

Median of reference time divided by candidate time within each round. Above 1× favors the column. Parentheses count faster rounds.

| Case | 64 | 160 | 320 | 480 | 960 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [single](raw/tickets53-single.json) | 0.974× (3/6) | 0.949× (3/6) | 0.970× (2/6) | 1.127× (5/6) | 0.974× (2/6) |
| [pair3](raw/tickets53-pair3.json) | 1.185× (6/6) | 1.216× (6/6) | 1.205× (6/6) | 1.154× (5/6) | 1.140× (5/6) |
| [pair3-last](raw/tickets53-pair3-last.json) | 1.166× (5/6) | 1.203× (6/6) | 1.169× (6/6) | 1.205× (6/6) | 1.193× (6/6) |
| [pair3-rotate](raw/tickets53-pair3-rotate.json) | 1.203× (6/6) | 1.045× (4/6) | 1.060× (5/6) | 1.262× (5/6) | 1.312× (5/6) |
| [observed0](raw/tickets53-observed0.json) | 1.098× (5/6) | 1.095× (5/6) | 1.211× (6/6) | 1.230× (6/6) | 1.268× (5/6) |

## Compared with the global queue at 64 rows

Median of reference time divided by candidate time within each round. Above 1× favors the column. Parentheses count faster rounds.

| Case | 0 default | 160 | 320 | 480 | 960 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [single](raw/tickets53-single.json) | 1.030× (3/6) | 0.974× (2/6) | 0.936× (2/6) | 1.117× (4/6) | 1.027× (4/6) |
| [pair3](raw/tickets53-pair3.json) | 0.844× (0/6) | 1.041× (4/6) | 1.011× (4/6) | 0.975× (3/6) | 1.001× (3/6) |
| [pair3-last](raw/tickets53-pair3-last.json) | 0.858× (1/6) | 1.052× (5/6) | 1.087× (4/6) | 1.076× (5/6) | 1.068× (5/6) |
| [pair3-rotate](raw/tickets53-pair3-rotate.json) | 0.831× (0/6) | 0.910× (2/6) | 0.917× (1/6) | 1.058× (4/6) | 1.118× (5/6) |
| [observed0](raw/tickets53-observed0.json) | 0.911× (1/6) | 1.034× (3/6) | 1.113× (5/6) | 1.098× (5/6) | 1.226× (5/6) |

## Width order within a sweep

Each comparison has three rounds with the reference earlier and three with the candidate earlier. These medians pool round ratios within the indicated group. A sweep runs all widths in a single process. The [case-level order splits](comparisons.csv) include six ratios and signed milliseconds saved for every width against both references. Inputs and masks repeat, so these rounds are correlated. Each timed report contributes six rounds, including each placement of the three-expert overlap.

| Group | Reference | Candidate | Median | Wins | Reference earlier | Candidate earlier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single input | 0 | 64 | 0.974× | 3/6 | 0.902× | 1.154× |
| Single input | 0 | 160 | 0.949× | 3/6 | 0.859× | 1.022× |
| Single input | 0 | 320 | 0.970× | 2/6 | 0.993× | 0.948× |
| Single input | 0 | 480 | 1.127× | 5/6 | 1.055× | 1.321× |
| Single input | 0 | 960 | 0.974× | 2/6 | 0.966× | 0.983× |
| Single input | 64 | 0 | 1.030× | 3/6 | 0.867× | 1.108× |
| Single input | 64 | 160 | 0.974× | 2/6 | 0.952× | 0.996× |
| Single input | 64 | 320 | 0.936× | 2/6 | 1.100× | 0.925× |
| Single input | 64 | 480 | 1.117× | 4/6 | 0.980× | 1.289× |
| Single input | 64 | 960 | 1.027× | 4/6 | 1.047× | 1.006× |
| Synthetic pairs | 0 | 64 | 1.192× | 17/18 | 1.199× | 1.170× |
| Synthetic pairs | 0 | 160 | 1.180× | 16/18 | 1.191× | 1.168× |
| Synthetic pairs | 0 | 320 | 1.190× | 17/18 | 1.105× | 1.197× |
| Synthetic pairs | 0 | 480 | 1.205× | 16/18 | 1.214× | 1.196× |
| Synthetic pairs | 0 | 960 | 1.181× | 16/18 | 1.144× | 1.197× |
| Synthetic pairs | 64 | 0 | 0.839× | 1/18 | 0.854× | 0.834× |
| Synthetic pairs | 64 | 160 | 1.041× | 11/18 | 1.035× | 1.053× |
| Synthetic pairs | 64 | 320 | 1.003× | 9/18 | 0.907× | 1.010× |
| Synthetic pairs | 64 | 480 | 1.040× | 12/18 | 1.133× | 1.015× |
| Synthetic pairs | 64 | 960 | 1.041× | 13/18 | 1.092× | 1.007× |
| Paired singleton masks | 0 | 64 | 1.098× | 5/6 | 1.089× | 1.108× |
| Paired singleton masks | 0 | 160 | 1.095× | 5/6 | 1.058× | 1.133× |
| Paired singleton masks | 0 | 320 | 1.211× | 6/6 | 1.058× | 1.212× |
| Paired singleton masks | 0 | 480 | 1.230× | 6/6 | 1.294× | 1.165× |
| Paired singleton masks | 0 | 960 | 1.268× | 5/6 | 1.308× | 1.227× |
| Paired singleton masks | 64 | 0 | 0.911× | 1/6 | 0.903× | 0.918× |
| Paired singleton masks | 64 | 160 | 1.034× | 3/6 | 0.991× | 1.076× |
| Paired singleton masks | 64 | 320 | 1.113× | 5/6 | 1.136× | 1.089× |
| Paired singleton masks | 64 | 480 | 1.098× | 5/6 | 1.017× | 1.146× |
| Paired singleton masks | 64 | 960 | 1.226× | 5/6 | 1.262× | 1.189× |

The [machine-readable results](summary.json) retain each layer’s expert multiplicities and every comparison at full precision. The [checksums](SHA256SUMS) cover the inputs, reports and tables.
