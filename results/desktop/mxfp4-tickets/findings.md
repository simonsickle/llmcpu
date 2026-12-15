# MXFP4 graph measurements

**Partial archive.** 10 of 17 reports passed. Missing cases include `pair1-rotate`, `pair2-rotate`, `observed24`, `observed32`, `observed40`, `observed48`, `observed56`.

The workers checked **3,593,134,080 FP32 values** across 2,292 graph executions. The 1,296 timed graphs account for 2,030,469,120 of those values. Checks repeat the same two activation sets. Each comparison is bitwise against GGML’s row dot.

These times cover synthetic expert projection graphs. Observed cases combine two singleton expert masks. Ordered verification matched singleton expert counts. Ordinary grouping changed some selections. See the [method and limitations](README.md) before interpreting ratios.

## Coverage

| Probe graphs | Sweep checks | Warm-ups | Timed graphs | Probe schedule calls | Probe panel prepares |
| --- | ---: | ---: | ---: | ---: | ---: |
| 240 | 108 | 648 | 1,296 | 51,840 | 2,814,912 |

Shared counts expert IDs selected by both inputs, summed across 24 layers. The histogram counts layers with 0, 1, 2, 3 or 4 shared experts. MiB measures initialized matrix payload. The two panel columns count preparations per graph in the separate probe process.

| Case | Shared | Layer histogram | MiB | Default panels | 64 panels | FP32 checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [probe](raw/tickets53-probe.json) | 72 | 0/0/0/24/0 | 1512.82 | 45,360 | 16,200 | 39,813,120 |
| [single](raw/tickets53-single.json) | — | — | 1210.25 | 12,960 | 12,960 | 209,018,880 |
| [pair3](raw/tickets53-pair3.json) | 72 | 0/0/0/24/0 | 1512.82 | 45,360 | 16,200 | 418,037,760 |
| [pair3-last](raw/tickets53-pair3-last.json) | 72 | 0/0/0/24/0 | 1512.82 | 45,360 | 16,200 | 418,037,760 |
| [pair3-rotate](raw/tickets53-pair3-rotate.json) | 72 | 0/0/0/24/0 | 1512.82 | 45,360 | 16,200 | 418,037,760 |
| [pair0](raw/tickets53-pair0.json) | 0 | 24/0/0/0/0 | 2420.51 | 25,920 | 25,920 | 418,037,760 |
| [pair4](raw/tickets53-pair4.json) | 96 | 0/0/0/0/24 | 1210.25 | 51,840 | 12,960 | 418,037,760 |
| [observed0](raw/tickets53-observed0.json) | 28 | 5/12/5/2/0 | 2067.52 | 33,480 | 22,140 | 418,037,760 |
| [observed8](raw/tickets53-observed8.json) | 62 | 0/2/9/10/3 | 1638.89 | 42,660 | 17,550 | 418,037,760 |
| [observed16](raw/tickets53-observed16.json) | 54 | 1/3/11/7/2 | 1739.74 | 40,500 | 18,630 | 418,037,760 |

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
| [pair0](raw/tickets53-pair0.json) | 98.381 | 93.063 | 97.432 | 91.060 | 95.492 | 89.812 |
| [pair4](raw/tickets53-pair4.json) | 66.296 | 57.663 | 57.973 | 51.470 | 54.459 | 50.015 |
| [observed0](raw/tickets53-observed0.json) | 77.048 | 71.946 | 71.352 | 65.762 | 61.095 | 58.742 |
| [observed8](raw/tickets53-observed8.json) | 80.465 | 74.261 | 69.360 | 69.203 | 66.563 | 68.122 |
| [observed16](raw/tickets53-observed16.json) | 87.614 | 73.040 | 70.359 | 69.254 | 73.731 | 70.845 |

## Compared with the default queue

Median of reference time divided by candidate time within each round. Above 1× favors the column. Parentheses count faster rounds.

| Case | 64 | 160 | 320 | 480 | 960 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [single](raw/tickets53-single.json) | 0.974× (3/6) | 0.949× (3/6) | 0.970× (2/6) | 1.127× (5/6) | 0.974× (2/6) |
| [pair3](raw/tickets53-pair3.json) | 1.185× (6/6) | 1.216× (6/6) | 1.205× (6/6) | 1.154× (5/6) | 1.140× (5/6) |
| [pair3-last](raw/tickets53-pair3-last.json) | 1.166× (5/6) | 1.203× (6/6) | 1.169× (6/6) | 1.205× (6/6) | 1.193× (6/6) |
| [pair3-rotate](raw/tickets53-pair3-rotate.json) | 1.203× (6/6) | 1.045× (4/6) | 1.060× (5/6) | 1.262× (5/6) | 1.312× (5/6) |
| [pair0](raw/tickets53-pair0.json) | 1.006× (3/6) | 1.068× (4/6) | 1.098× (5/6) | 0.999× (3/6) | 1.079× (4/6) |
| [pair4](raw/tickets53-pair4.json) | 1.238× (5/6) | 1.166× (4/6) | 1.217× (5/6) | 1.185× (6/6) | 1.226× (6/6) |
| [observed0](raw/tickets53-observed0.json) | 1.098× (5/6) | 1.095× (5/6) | 1.211× (6/6) | 1.230× (6/6) | 1.268× (5/6) |
| [observed8](raw/tickets53-observed8.json) | 1.075× (6/6) | 1.156× (6/6) | 1.163× (6/6) | 1.198× (6/6) | 1.167× (6/6) |
| [observed16](raw/tickets53-observed16.json) | 1.221× (6/6) | 1.321× (5/6) | 1.206× (6/6) | 1.211× (6/6) | 1.177× (6/6) |

## Compared with the global queue at 64 rows

Median of reference time divided by candidate time within each round. Above 1× favors the column. Parentheses count faster rounds.

| Case | 0 default | 160 | 320 | 480 | 960 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [single](raw/tickets53-single.json) | 1.030× (3/6) | 0.974× (2/6) | 0.936× (2/6) | 1.117× (4/6) | 1.027× (4/6) |
| [pair3](raw/tickets53-pair3.json) | 0.844× (0/6) | 1.041× (4/6) | 1.011× (4/6) | 0.975× (3/6) | 1.001× (3/6) |
| [pair3-last](raw/tickets53-pair3-last.json) | 0.858× (1/6) | 1.052× (5/6) | 1.087× (4/6) | 1.076× (5/6) | 1.068× (5/6) |
| [pair3-rotate](raw/tickets53-pair3-rotate.json) | 0.831× (0/6) | 0.910× (2/6) | 0.917× (1/6) | 1.058× (4/6) | 1.118× (5/6) |
| [pair0](raw/tickets53-pair0.json) | 0.994× (3/6) | 1.045× (4/6) | 1.116× (4/6) | 0.987× (1/6) | 1.013× (3/6) |
| [pair4](raw/tickets53-pair4.json) | 0.808× (1/6) | 1.011× (3/6) | 1.048× (4/6) | 1.028× (3/6) | 0.974× (2/6) |
| [observed0](raw/tickets53-observed0.json) | 0.911× (1/6) | 1.034× (3/6) | 1.113× (5/6) | 1.098× (5/6) | 1.226× (5/6) |
| [observed8](raw/tickets53-observed8.json) | 0.931× (0/6) | 1.073× (5/6) | 1.069× (5/6) | 1.090× (6/6) | 1.081× (6/6) |
| [observed16](raw/tickets53-observed16.json) | 0.819× (0/6) | 1.000× (3/6) | 1.054× (4/6) | 0.932× (3/6) | 0.996× (3/6) |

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
| Synthetic pairs | 0 | 64 | 1.192× | 25/30 | 1.199× | 1.170× |
| Synthetic pairs | 0 | 160 | 1.143× | 24/30 | 1.149× | 1.137× |
| Synthetic pairs | 0 | 320 | 1.181× | 27/30 | 1.180× | 1.183× |
| Synthetic pairs | 0 | 480 | 1.188× | 25/30 | 1.181× | 1.189× |
| Synthetic pairs | 0 | 960 | 1.170× | 26/30 | 1.144× | 1.188× |
| Synthetic pairs | 64 | 0 | 0.839× | 5/30 | 0.854× | 0.834× |
| Synthetic pairs | 64 | 160 | 1.036× | 18/30 | 1.035× | 1.037× |
| Synthetic pairs | 64 | 320 | 1.011× | 17/30 | 1.009× | 1.071× |
| Synthetic pairs | 64 | 480 | 1.017× | 16/30 | 1.023× | 1.015× |
| Synthetic pairs | 64 | 960 | 1.019× | 18/30 | 1.036× | 1.007× |
| Paired singleton masks | 0 | 64 | 1.108× | 17/18 | 1.098× | 1.149× |
| Paired singleton masks | 0 | 160 | 1.160× | 16/18 | 1.153× | 1.250× |
| Paired singleton masks | 0 | 320 | 1.201× | 18/18 | 1.149× | 1.221× |
| Paired singleton masks | 0 | 480 | 1.209× | 18/18 | 1.218× | 1.203× |
| Paired singleton masks | 0 | 960 | 1.177× | 17/18 | 1.183× | 1.172× |
| Paired singleton masks | 64 | 0 | 0.902× | 1/18 | 0.870× | 0.911× |
| Paired singleton masks | 64 | 160 | 1.055× | 11/18 | 0.991× | 1.064× |
| Paired singleton masks | 64 | 320 | 1.070× | 14/18 | 1.072× | 1.069× |
| Paired singleton masks | 64 | 480 | 1.062× | 14/18 | 1.023× | 1.082× |
| Paired singleton masks | 64 | 960 | 1.057× | 14/18 | 1.057× | 1.057× |

The [machine-readable results](summary.json) retain each layer’s expert multiplicities and every comparison at full precision. The [checksums](SHA256SUMS) cover the inputs, reports and tables.
