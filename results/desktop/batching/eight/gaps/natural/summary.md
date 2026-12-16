# Short chat queues

Each model answers the same 32 independent questions on one server per arm. The controls use one slot and the original eight-slot scheduler. The experimental eight-slot scheduler groups separated active slots. Each answer matched the one-slot token IDs, stop type, text digest and complete FP32 logit row digests.

## Score runs

FP32 counts include 16 isolated probes. The other counts cover only the queue. Graph counts measure how often the server ran the model. Timings require separate trials.

| Model | Prompt IDs | Output IDs | EOS | FP32 values per arm | Solo calls | Default calls | Gaps calls | Gap graphs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [granite-moe](raw/gapchat62-granite-scores.json.gz) | 687 | 309 | 14 | 18,334,815 | 309 | 114 | 83 | 29 |
| [qwen3-0.6b](raw/gapchat62-q3-scores.json.gz) | 764 | 336 | 14 | 58,343,424 | 336 | 131 | 85 | 31 |

## [granite-moe](raw/gapchat62-granite-time6.json.gz), 6 pairs

Default and Gaps columns show medians across launches. Paired is the median of default divided by gaps within each pair. Above 1 means less time or fewer calls with gap grouping. Each launch contributes one median and one nearest-rank p95 over its 32 requests.

| Measure | Default | Gaps | Paired |
|---|---:|---:|---:|
| Whole queue (s) | 4.339 | 4.137 | 1.113× |
| Graph calls | 115.5 | 82.0 | 1.446× |
| Request latency (ms) | 1020.2 | 1000.5 | 1.037× |
| p95 request latency (ms) | 1907.8 | 1796.8 | 1.078× |
| Time from barrier to reply (ms) | 2569.0 | 2348.0 | 1.080× |
| p95 time from barrier to reply (ms) | 4316.3 | 4055.1 | 1.105× |

Gap grouping finished first in 5 of 6 pairs. The wall ratio was 1.123× with default launched first and 1.042× with gaps first.

| Other launch medians | Default | Gaps |
|---|---:|---:|
| Requests/s | 7.37 | 7.74 |
| Output IDs/s | 71.21 | 74.76 |
| Live refills | 24.00 | 24.00 |
| Wait before HTTP (ms) | 1414.64 | 1352.87 |
| p95 wait before HTTP (ms) | 3637.40 | 3502.26 |

### Per-request latency

The interval runs from this client's HTTP submission to its parsed and validated reply. Queue wait is excluded. The same rotation is used for both arms of each pair. The slot that picks up a waiting question can differ.

| Question | Prompt IDs | Output IDs | Stop | Default ms | Gaps ms | Paired | Gaps wins |
|---|---:|---:|---|---:|---:|---:|---:|
| city | 20 | 3 | eos | 383.0 | 415.0 | 1.014× | 4/6 |
| count | 25 | 11 | limit | 909.7 | 932.3 | 1.027× | 5/6 |
| word | 15 | 3 | eos | 373.0 | 341.0 | 1.056× | 5/6 |
| plan | 20 | 13 | limit | 1108.7 | 1160.5 | 0.985× | 3/6 |
| math | 21 | 9 | eos | 822.7 | 823.7 | 0.982× | 2/6 |
| names | 19 | 8 | limit | 1157.2 | 1115.4 | 1.002× | 3/6 |
| bool | 19 | 3 | eos | 672.5 | 625.2 | 0.951× | 3/6 |
| days | 21 | 7 | limit | 1129.9 | 1112.2 | 1.016× | 3/6 |
| two | 22 | 3 | eos | 428.0 | 403.9 | 1.075× | 5/6 |
| seasons | 17 | 15 | limit | 1841.8 | 1657.5 | 1.111× | 5/6 |
| result | 23 | 4 | eos | 750.6 | 620.5 | 1.041× | 5/6 |
| spanish | 22 | 10 | limit | 1417.9 | 1214.3 | 1.150× | 5/6 |
| flag | 18 | 3 | eos | 622.3 | 546.9 | 1.144× | 5/6 |
| poem | 21 | 14 | limit | 1925.7 | 1699.4 | 1.144× | 5/6 |
| say | 15 | 2 | eos | 458.4 | 390.8 | 1.240× | 5/6 |
| ideas | 17 | 9 | limit | 1242.0 | 1072.0 | 1.213× | 5/6 |
| python | 30 | 3 | eos | 582.4 | 517.2 | 1.148× | 5/6 |
| french | 22 | 13 | limit | 1785.4 | 1561.9 | 1.159× | 5/6 |
| japanese | 28 | 7 | eos | 897.2 | 709.8 | 1.200× | 5/6 |
| sort | 19 | 17 | limit | 1781.5 | 1743.4 | 1.098× | 5/6 |
| german | 30 | 3 | eos | 406.5 | 347.6 | 1.154× | 4/6 |
| sql | 18 | 16 | limit | 1666.1 | 1564.7 | 0.999× | 3/6 |
| emoji | 17 | 4 | eos | 412.9 | 569.4 | 0.822× | 1/6 |
| portuguese | 24 | 11 | limit | 1118.6 | 1151.5 | 1.012× | 3/6 |
| length | 24 | 2 | eos | 339.6 | 293.7 | 0.908× | 2/6 |
| json | 22 | 15 | limit | 1515.7 | 1464.9 | 1.058× | 4/6 |
| arithmetic | 31 | 20 | limit | 1834.3 | 1712.4 | 1.107× | 5/6 |
| ideas2 | 18 | 12 | limit | 1115.9 | 1071.6 | 1.054× | 4/6 |
| lang | 20 | 20 | eos | 1687.0 | 1663.1 | 1.038× | 3/6 |
| chinese | 23 | 14 | limit | 1224.0 | 1178.8 | 1.014× | 3/6 |
| regex | 18 | 20 | limit | 1332.8 | 1336.5 | 1.084× | 5/6 |
| reorder | 28 | 15 | limit | 1204.7 | 1162.4 | 1.093× | 5/6 |

## [qwen3-0.6b](raw/gapchat62-q3-time6.json.gz), 6 pairs

Default and Gaps columns show medians across launches. Paired is the median of default divided by gaps within each pair. Above 1 means less time or fewer calls with gap grouping. Each launch contributes one median and one nearest-rank p95 over its 32 requests.

| Measure | Default | Gaps | Paired |
|---|---:|---:|---:|
| Whole queue (s) | 6.223 | 5.476 | 1.054× |
| Graph calls | 117.5 | 84.5 | 1.374× |
| Request latency (ms) | 1348.8 | 1269.0 | 1.058× |
| p95 request latency (ms) | 2915.3 | 2576.0 | 1.116× |
| Time from barrier to reply (ms) | 3645.5 | 3477.7 | 1.015× |
| p95 time from barrier to reply (ms) | 6042.1 | 5424.5 | 1.055× |

Gap grouping finished first in 6 of 6 pairs. The wall ratio was 1.185× with default launched first and 1.039× with gaps first.

| Other launch medians | Default | Gaps |
|---|---:|---:|
| Requests/s | 5.14 | 5.84 |
| Output IDs/s | 54.00 | 61.36 |
| Live refills | 24.00 | 24.00 |
| Wait before HTTP (ms) | 2138.47 | 2057.98 |
| p95 wait before HTTP (ms) | 5030.76 | 4783.94 |

### Per-request latency

The interval runs from this client's HTTP submission to its parsed and validated reply. Queue wait is excluded. The same rotation is used for both arms of each pair. The slot that picks up a waiting question can differ.

| Question | Prompt IDs | Output IDs | Stop | Default ms | Gaps ms | Paired | Gaps wins |
|---|---:|---:|---|---:|---:|---:|---:|
| city | 24 | 2 | eos | 469.0 | 462.4 | 0.863× | 2/6 |
| count | 29 | 11 | limit | 1595.6 | 1450.3 | 1.074× | 4/6 |
| word | 19 | 3 | eos | 660.7 | 678.6 | 0.980× | 3/6 |
| plan | 21 | 13 | limit | 1680.9 | 1441.7 | 1.166× | 6/6 |
| math | 25 | 9 | eos | 1183.1 | 1108.6 | 1.108× | 4/6 |
| names | 22 | 8 | limit | 1378.0 | 1528.9 | 1.083× | 5/6 |
| bool | 22 | 3 | eos | 914.6 | 873.2 | 1.019× | 3/6 |
| days | 25 | 7 | limit | 1224.6 | 1360.8 | 1.134× | 5/6 |
| two | 25 | 2 | eos | 581.9 | 300.6 | 1.538× | 4/6 |
| seasons | 21 | 15 | limit | 2032.6 | 2072.9 | 1.087× | 4/6 |
| result | 27 | 23 | eos | 3349.4 | 3315.0 | 0.988× | 2/6 |
| spanish | 24 | 10 | limit | 1610.3 | 1598.9 | 1.045× | 4/6 |
| flag | 21 | 8 | eos | 1206.4 | 1269.4 | 1.035× | 4/6 |
| poem | 22 | 14 | limit | 2174.4 | 2133.9 | 0.963× | 2/6 |
| say | 18 | 2 | eos | 421.1 | 349.8 | 1.000× | 3/6 |
| ideas | 21 | 9 | limit | 1322.8 | 1316.0 | 1.051× | 5/6 |
| python | 32 | 9 | eos | 1251.9 | 1276.9 | 1.093× | 4/6 |
| french | 24 | 13 | limit | 2043.6 | 1887.5 | 1.032× | 4/6 |
| japanese | 25 | 2 | eos | 406.9 | 341.7 | 1.105× | 5/6 |
| sort | 23 | 17 | limit | 2082.1 | 1926.8 | 1.124× | 4/6 |
| german | 25 | 3 | eos | 493.0 | 436.1 | 0.948× | 3/6 |
| sql | 22 | 16 | limit | 1980.6 | 1815.5 | 1.084× | 4/6 |
| emoji | 21 | 2 | eos | 419.3 | 531.7 | 0.929× | 3/6 |
| portuguese | 23 | 11 | limit | 1431.5 | 1352.6 | 1.101× | 5/6 |
| length | 28 | 24 | limit | 2838.6 | 2516.9 | 1.142× | 5/6 |
| json | 26 | 15 | limit | 1835.7 | 1615.8 | 1.075× | 5/6 |
| arithmetic | 33 | 12 | eos | 1444.7 | 1182.7 | 1.135× | 4/6 |
| ideas2 | 22 | 12 | limit | 1374.3 | 1265.3 | 1.108× | 5/6 |
| lang | 22 | 12 | eos | 1456.7 | 1312.4 | 1.117× | 5/6 |
| chinese | 22 | 14 | limit | 1460.4 | 1359.9 | 1.178× | 4/6 |
| regex | 22 | 20 | limit | 1684.5 | 1465.6 | 1.172× | 6/6 |
| reorder | 28 | 15 | limit | 1295.1 | 1109.2 | 1.167× | 6/6 |

[Method and limitations](README.md) · [All questions](check.py) · [Capture index](captures.json)
