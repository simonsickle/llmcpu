# Softmax time on 64-column attention rows

[Method](README.md) · [Original intervals](time.csv) · [Source and executable hashes](metadata.json)

A calls the original AVX2 function. B enables the wider implementation with per-row fallback. Each path processes 65,536 rows in each measured round. Per-row times are separate medians. The paired ratio divides A time by B time within each round before taking the median. A ratio above one favors B. Each order split has four rounds. Combined divides the total times.

| Triangular tiles | Eligible rows | A ns/row | B ns/row | Paired | B wins | A first | B first | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 100.00% | 28.55 | 21.74 | 1.3259× | 8/8 | 1.3127× | 1.3663× | 1.3195× |
| 1 in 1 | 1.56% | 68.88 | 69.25 | 0.9937× | 3/8 | 0.9988× | 0.9914× | 1.0007× |
| 1 in 8 | 87.70% | 34.30 | 27.46 | 1.2494× | 8/8 | 1.2093× | 1.2494× | 1.2143× |
| 1 in 64 | 98.46% | 29.68 | 22.19 | 1.3442× | 8/8 | 1.3327× | 1.3543× | 1.3288× |

Both paths processed 2,097,152 measured rows each. The harness compared all 134,217,728 FP32 outputs and 2,097,152 FP64 sums after paired execution. The comparison runs outside the clocks. These timings cover the row operation on synthetic inputs.
