# Streaming JSON lists with a 31-token forecast

[Method](README.md) · [All statistics](captures.json) · [Source and executable hashes](launch.sha256)

The original setting allows 15 draft tokens. Early 15 adds the first list guess. Early 31 and Early 63 can also propose more tokens after the list format matches.

Each score check compares all committed scores, token IDs, text and stopping conditions with direct decoding. Strict checks include one string per line. A failed grade can match direct decoding. The plain question runs twice and is counted once. The widest verification batch includes the anchor.

## qwen3-0.6b · proof

[Report](raw/stream118-q3-proof.json.gz) · [Log](raw/stream118-q3-proof.log.gz)

Tasks included in the timing total — list, labels

| Task | Correct values | Strict | Output IDs | FP32 per setting | Early 31 accepted / offered | Widest batch |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| clipped | False | False | 27 | 4,102,272 | 22 / 22 | 13 |
| labels | True | True | 149 | 22,638,464 | 139 / 139 | 32 |
| list | True | True | 121 | 18,384,256 | 112 / 112 | 32 |
| object | True | True | 24 | 3,646,464 | 13 / 21 | 8 |
| plain | True | True | 2 | 303,872 | 0 / 0 | 0 |
| reverse | False | False | 41 | 6,229,376 | 14 / 30 | 13 |

## qwen3-0.6b · avx2

[Report](raw/stream118-q3-avx2.json.gz) · [Log](raw/stream118-q3-avx2.log.gz)

| Task | Correct values | Strict | Output IDs | FP32 per setting | Early 31 accepted / offered | Widest batch |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| clipped | False | False | 27 | 4,102,272 | 22 / 22 | 13 |
| list | True | True | 121 | 18,384,256 | 112 / 112 | 32 |
| plain | True | True | 2 | 303,872 | 0 / 0 | 0 |
| reverse | False | False | 41 | 6,229,376 | 14 / 30 | 13 |

## qwen3-0.6b · time

[Report](raw/stream118-q3-time.json.gz) · [Log](raw/stream118-q3-time.log.gz)

Request times exclude startup. First visible text and the longest pause between chunks are measured per request. The worst pause is the maximum over all four rounds.

| Task | Draft limit | Median ms | Median first text ms | Median longest pause ms | Worst pause ms |
| --- | --- | ---: | ---: | ---: | ---: |
| list | 15 | 1355.18 | 334.84 | 136.13 | 203.33 |
| list | Early 15 | 1266.50 | 419.79 | 127.67 | 142.39 |
| list | Early 31 | 1112.39 | 355.07 | 207.57 | 285.74 |
| list | Early 63 | 1092.64 | 362.08 | 320.50 | 446.88 |
| labels | 15 | 1610.93 | 346.01 | 179.20 | 246.84 |
| labels | Early 15 | 1462.02 | 347.69 | 127.37 | 284.25 |
| labels | Early 31 | 1391.94 | 385.71 | 217.76 | 392.92 |
| labels | Early 63 | 1383.10 | 412.41 | 359.63 | 414.21 |
| total | 15 | 2966.12 | — | — | — |
| total | Early 15 | 2735.66 | — | — | — |
| total | Early 31 | 2490.99 | — | — | — |
| total | Early 63 | 2504.01 | — | — | — |

Each pair compares Early 31 with one other setting. A ratio above one favors Early 31. Order columns give the median ratio for each order. Overall divides summed times. Pause savings are the median paired reduction in the longest gap. Negative savings mean longer pauses.

| Task | Other | Paired | Faster | Other first | Early 31 first | Overall | Shorter pauses | Pause savings ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| list | 15 | 1.109× | 3/4 | 1.109× | 1.215× | 1.132× | 1/4 | -90.46 |
| list | Early 15 | 1.024× | 2/4 | 0.977× | 1.254× | 1.085× | 0/4 | -88.71 |
| list | Early 63 | 1.052× | 3/4 | 0.819× | 1.103× | 0.928× | 4/4 | 119.71 |
| labels | 15 | 1.100× | 4/4 | 1.088× | 1.284× | 1.181× | 1/4 | -83.30 |
| labels | Early 15 | 1.051× | 3/4 | 1.063× | 1.051× | 1.040× | 1/4 | -85.17 |
| labels | Early 63 | 0.993× | 2/4 | 0.985× | 0.993× | 0.975× | 3/4 | 128.54 |
| total | 15 | 1.097× | 4/4 | 1.097× | 1.250× | 1.159× | — | — |
| total | Early 15 | 1.099× | 2/4 | 1.025× | 1.138× | 1.061× | — | — |
| total | Early 63 | 1.041× | 3/4 | 0.907× | 1.041× | 0.953× | — | — |

## qwen2.5-1.5b · proof

[Report](raw/stream118-q2-proof.json.gz) · [Log](raw/stream118-q2-proof.log.gz)

Tasks included in the timing total — list, labels

| Task | Correct values | Strict | Output IDs | FP32 per setting | Early 31 accepted / offered | Widest batch |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| clipped | False | False | 27 | 4,102,272 | 20 / 22 | 13 |
| labels | True | True | 153 | 23,246,208 | 140 / 145 | 32 |
| list | True | True | 125 | 18,992,000 | 113 / 118 | 32 |
| object | True | True | 24 | 3,646,464 | 13 / 21 | 8 |
| plain | True | True | 2 | 303,872 | 0 / 0 | 0 |
| reverse | False | False | 36 | 5,469,696 | 2 / 18 | 3 |

## qwen2.5-1.5b · avx2

[Report](raw/stream118-q2-avx2.json.gz) · [Log](raw/stream118-q2-avx2.log.gz)

| Task | Correct values | Strict | Output IDs | FP32 per setting | Early 31 accepted / offered | Widest batch |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| clipped | False | False | 27 | 4,102,272 | 20 / 22 | 13 |
| list | True | True | 125 | 18,992,000 | 113 / 118 | 32 |
| plain | True | True | 2 | 303,872 | 0 / 0 | 0 |
| reverse | False | False | 36 | 5,469,696 | 2 / 18 | 3 |

## qwen2.5-1.5b · time

[Report](raw/stream118-q2-time.json.gz) · [Log](raw/stream118-q2-time.log.gz)

Request times exclude startup. First visible text and the longest pause between chunks are measured per request. The worst pause is the maximum over all four rounds.

| Task | Draft limit | Median ms | Median first text ms | Median longest pause ms | Worst pause ms |
| --- | --- | ---: | ---: | ---: | ---: |
| list | 15 | 2814.92 | 787.86 | 260.44 | 411.27 |
| list | Early 15 | 2512.10 | 694.53 | 297.99 | 348.08 |
| list | Early 31 | 2546.74 | 758.90 | 428.79 | 506.35 |
| list | Early 63 | 2363.39 | 769.05 | 692.76 | 891.67 |
| labels | 15 | 3181.00 | 747.11 | 279.33 | 375.58 |
| labels | Early 15 | 3094.67 | 764.05 | 334.81 | 399.07 |
| labels | Early 31 | 2760.88 | 758.31 | 468.06 | 580.32 |
| labels | Early 63 | 2752.27 | 716.76 | 750.55 | 906.10 |
| total | 15 | 5995.92 | — | — | — |
| total | Early 15 | 5647.96 | — | — | — |
| total | Early 31 | 5339.75 | — | — | — |
| total | Early 63 | 5160.98 | — | — | — |

Each pair compares Early 31 with one other setting. A ratio above one favors Early 31. Order columns give the median ratio for each order. Overall divides summed times. Pause savings are the median paired reduction in the longest gap. Negative savings mean longer pauses.

| Task | Other | Paired | Faster | Other first | Early 31 first | Overall | Shorter pauses | Pause savings ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| list | 15 | 1.042× | 2/4 | 1.079× | 1.042× | 1.054× | 0/4 | -139.73 |
| list | Early 15 | 0.963× | 1/4 | 1.007× | 0.881× | 0.943× | 0/4 | -130.80 |
| list | Early 63 | 0.898× | 1/4 | 1.120× | 0.786× | 0.944× | 4/4 | 260.35 |
| labels | 15 | 1.152× | 4/4 | 1.166× | 1.152× | 1.162× | 0/4 | -154.61 |
| labels | Early 15 | 1.087× | 3/4 | 1.106× | 1.079× | 1.092× | 0/4 | -99.13 |
| labels | Early 63 | 0.966× | 2/4 | 0.966× | 0.953× | 0.962× | 3/4 | 316.61 |
| total | 15 | 1.096× | 3/4 | 1.125× | 1.096× | 1.110× | — | — |
| total | Early 15 | 1.035× | 3/4 | 1.058× | 0.980× | 1.020× | — | — |
| total | Early 63 | 0.942× | 1/4 | 1.037× | 0.868× | 0.953× | — | — |
