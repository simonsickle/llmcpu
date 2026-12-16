# Sharing Q4_K weights across two Qwen2.5 1.5B requests

[Method](README.md) · [All comparisons](captures.json) · [Native checks](native.log) · [Build](build.json)

Within each CPU path, both concurrent settings reproduced the serial answers, token IDs and the full FP32 vocabulary score digest for every output position. Counts cover two requests with 223 input and 128 output tokens in total.

Each two-input call computes one token per slot after the two first tokens. The grouped marker confirms a first use somewhere in the run. It cannot count individual matrix products. The wide control must leave this marker at zero.

| CPU path | Log | Setting | Target calls | Two-input calls | FP32 scores checked | Grouped marker |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [AVX2](raw/narrow219-check.json.gz) | [Log](raw/narrow219-check.log.gz) | solo | 128 | 0 | 19,447,808 | 0 |
| [AVX2](raw/narrow219-check.json.gz) | [Log](raw/narrow219-check.log.gz) | plain | 66 | 62 | 19,447,808 | 0 |
| [AVX2](raw/narrow219-check.json.gz) | [Log](raw/narrow219-check.log.gz) | group | 65 | 63 | 19,447,808 | 1 |
| [256-bit VNNI](raw/narrow219-vl.json.gz) | [Log](raw/narrow219-vl.log.gz) | solo | 128 | 0 | 19,447,808 | 0 |
| [256-bit VNNI](raw/narrow219-vl.json.gz) | [Log](raw/narrow219-vl.log.gz) | plain | 65 | 63 | 19,447,808 | 0 |
| [256-bit VNNI](raw/narrow219-vl.json.gz) | [Log](raw/narrow219-vl.log.gz) | group | 65 | 63 | 19,447,808 | 1 |
| [AVX-512 VNNI](raw/narrow219-wide.json.gz) | [Log](raw/narrow219-wide.log.gz) | solo | 128 | 0 | 19,447,808 | 0 |
| [AVX-512 VNNI](raw/narrow219-wide.json.gz) | [Log](raw/narrow219-wide.log.gz) | plain | 66 | 62 | 19,447,808 | 0 |
| [AVX-512 VNNI](raw/narrow219-wide.json.gz) | [Log](raw/narrow219-wide.log.gz) | group | 66 | 62 | 19,447,808 | 0 |

The serial traces also allow a comparison across CPU settings. A match across settings is optional. Each concurrent run must match its own serial reference.

| Serial control | IDs, text and stops vs AVX2 | All score digests vs AVX2 |
| --- | --- | --- |
| 256-bit VNNI | Match | Match |
| AVX-512 VNNI | Match | Match |

## AVX2 with three workers

[Raw timings](raw/narrow219-time.json.gz) · [Log](raw/narrow219-time.log.gz)

All eight rounds reproduced this CPU path’s answers. Combined throughput divides 128 tokens by the median time from simultaneous release until both streams closed, including prompts. The counts exclude the warm-up.

| Setting | Combined tokens/s | Two-input calls by round |
| --- | ---: | --- |
| plain | 22.90 | 63, 63, 62, 62, 62, 63, 62, 63 |
| group | 25.60 | 62, 62, 62, 62, 62, 62, 62, 62 |

A is plain and B is grouped. Times are medians in milliseconds. Paired divides A by B within each round before taking the median. Above one favors B. AB and BA show the four rounds in each order. Overall divides total durations.

| Interval | A ms | B ms | Paired | B wins | AB | BA | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both complete | 5,588.95 | 4,999.37 | 1.1663× | 7/8 | 1.2056× | 1.0853× | 1.1399× |
| Both first tokens | 1,546.73 | 1,436.78 | 1.0417× | 6/8 | 1.0417× | 1.0544× | 1.0158× |
| Later first to later last | 4,102.44 | 3,505.94 | 1.1996× | 8/8 | 1.2779× | 1.1344× | 1.1937× |
| Cache question | 5,588.90 | 4,977.60 | 1.1706× | 7/8 | 1.2094× | 1.0864× | 1.1424× |
| Newsletter | 5,549.37 | 4,980.14 | 1.1620× | 7/8 | 1.2058× | 1.0899× | 1.1421× |

### Duration ratios by round

| Interval | 1 AB | 2 BA | 3 BA | 4 AB | 5 AB | 6 BA | 7 BA | 8 AB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both complete | 1.2071× | 1.2034× | 1.0415× | 1.2041× | 1.1003× | 1.1292× | 0.9838× | 1.2638× |
| Later first to later last | 1.2897× | 1.2107× | 1.0179× | 1.2661× | 1.0787× | 1.1884× | 1.0803× | 1.4191× |

## 256-bit VNNI with three workers

[Raw timings](raw/narrow219-vltime.json.gz) · [Log](raw/narrow219-vltime.log.gz)

All eight rounds reproduced this CPU path’s answers. Combined throughput divides 128 tokens by the median time from simultaneous release until both streams closed, including prompts. The counts exclude the warm-up.

| Setting | Combined tokens/s | Two-input calls by round |
| --- | ---: | --- |
| plain | 23.70 | 62, 62, 62, 62, 62, 63, 62, 62 |
| group | 26.44 | 62, 62, 62, 63, 63, 63, 63, 62 |

A is plain and B is grouped. Times are medians in milliseconds. Paired divides A by B within each round before taking the median. Above one favors B. AB and BA show the four rounds in each order. Overall divides total durations.

| Interval | A ms | B ms | Paired | B wins | AB | BA | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both complete | 5,400.74 | 4,841.33 | 1.1339× | 7/8 | 1.1339× | 1.1083× | 1.1149× |
| Both first tokens | 1,498.44 | 1,512.22 | 0.9868× | 3/8 | 0.9753× | 0.9955× | 0.9757× |
| Later first to later last | 3,876.25 | 3,263.60 | 1.1995× | 7/8 | 1.2183× | 1.1491× | 1.1801× |
| Cache question | 5,382.91 | 4,841.13 | 1.1339× | 7/8 | 1.1339× | 1.1085× | 1.1160× |
| Newsletter | 5,383.86 | 4,826.34 | 1.1308× | 7/8 | 1.1308× | 1.1104× | 1.1117× |

### Duration ratios by round

| Interval | 1 AB | 2 BA | 3 BA | 4 AB | 5 AB | 6 BA | 7 BA | 8 AB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both complete | 1.1404× | 1.1499× | 1.0667× | 1.1208× | 1.1274× | 1.1595× | 0.9486× | 1.2311× |
| Later first to later last | 1.2312× | 1.1938× | 1.1043× | 1.1803× | 1.2053× | 1.2320× | 0.9904× | 1.3485× |
