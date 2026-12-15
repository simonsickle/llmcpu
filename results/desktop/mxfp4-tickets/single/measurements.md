# Singleton MXFP4 work distribution

The median paired ratio was **1.0302×** with the 480-row schedule faster in **5 of 8 pairs**. The median absolute deviation of the ratios was 0.1235. Ratios divide default time by candidate time in the same round.

With the default first, the median ratio was 1.0302×. With the candidate first it was 0.9645×. Each order appears four times. No round was discarded.

| Scheduler | Observed work items in proof | Median ms/ID | Median IDs/s | CPU ms/64 IDs | Prefix ms | Gap ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 829,440 | 86.354 | 11.581 | 16538.76 | 739.52 | 4.74 |
| 480 rows | 110,592 | 84.004 | 11.906 | 16081.25 | 901.25 | 4.79 |

Rates and durations are medians of eight passes per scheduler. Each pass feeds 64 known IDs one at a time. The clock covers synchronized model calls. The prefix and inter-call gaps are shown separately.

| Scheduler | Measured calls | Mean ms | p95 ms | CPU time / (3 × wall) |
| --- | ---: | ---: | ---: | ---: |
| Default | 512 | 87.013 | 109.547 | 99.74% |
| 480 rows | 512 | 88.103 | 122.038 | 99.72% |

These figures pool measured calls within each arm. The 95th percentile uses the nearest rank. CPU time can include active waiting. The pooled mean gives long calls more influence than the median of paired pass ratios.

| Round | First | Default ms | 480 rows ms | Ratio | Major faults A/B | Involuntary switches A/B |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Default | 5969.481 | 4953.372 | 1.2051× | 0/0 | 148/62 |
| 2 | 480 rows | 5492.223 | 5166.490 | 1.0630× | 0/0 | 83/109 |
| 3 | 480 rows | 6253.884 | 5576.604 | 1.1215× | 0/0 | 51/85 |
| 4 | Default | 6437.896 | 7362.491 | 0.8744× | 0/0 | 47/83 |
| 5 | 480 rows | 5203.517 | 6441.223 | 0.8078× | 0/0 | 30/40 |
| 6 | Default | 4911.374 | 4855.794 | 1.0114× | 0/0 | 36/32 |
| 7 | Default | 5561.057 | 5301.118 | 1.0490× | 0/0 | 50/34 |
| 8 | 480 rows | 4721.003 | 5451.450 | 0.8660× | 0/0 | 46/42 |

A is the default per-expert queue and B is the shared 480-row queue. Linux process counters cover the same model intervals. Setup, warm-up, score hashing and other work appear separately in the [timing transcript](raw/decode61-time.txt).

## Numerical checks

Both proof arms, both timing warm-ups and all 16 measured passes reproduced the final prompt vector and all 12,869,632 continuation FP32 values per pass. Each continuation contained 64 vectors of 201,088 logits. They share SHA-256 `21419f621117b1afcc69223fcbaf91c32c7a0bf54198314af64a420b3596f98b`.

The separate row observer verified 829,440 real work items on the default scheduler and 110,592 on the shared queue. Each arm visited 18,432 selected expert projections. The timing executable checked all dispatch counts while leaving the per-item observer unlinked.
