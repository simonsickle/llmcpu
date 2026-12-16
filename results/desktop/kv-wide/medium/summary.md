# Qwen3 0.6B paired attention from 1,025 keys

[Method](README.md) · [Native checks](native.log) · [Build](build.json) · [Statistics](captures.json)

A starts pairing at 2,049 keys. B starts at 1,025 keys. Both use the same mapped Q8_0 weights and three Linux workers.

[Score proof](raw/mid204-check.json.gz) · [Log](raw/mid204-check.log.gz)

All seven requests per setting matched on output IDs, text and full vocabulary digests. Each row below counts work for one setting. Cached positions include repeated prompts.

| Phase | Requests | Prompt IDs evaluated | Cached IDs | Generated IDs | FP32 values checked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Score check | 7 | 2,053 | 7,680 | 224 | 34,033,664 |
| Timing run including setup requests | 31 | 2,077 | 42,496 | 992 | 0 |

[Timing pairs](raw/mid204-time.json.gz) · [Log](raw/mid204-time.log.gz)

Each timed request reuses all but one input token. The first-to-last interval covers 31 generation steps. Complete requests include the first token. Times are medians in milliseconds. Ratios divide A time by B time within each pair. Values above one favor B. The order columns split those pairs by which setting ran first. Overall divides the sums of all eight times per setting.

| Prompt | Interval | A ms | B ms | Median paired ratio | B wins | A first | B first | Overall |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,025 | First to last token | 1,178.24 | 1,010.73 | 1.1097× | 7/8 | 1.2591× | 1.0823× | 1.1634× |
| 1,025 | First token | 39.15 | 36.19 | 1.1079× | 5/8 | 1.0705× | 1.1079× | 1.2788× |
| 1,025 | Complete request | 1,217.78 | 1,045.00 | 1.1110× | 8/8 | 1.2477× | 1.0773× | 1.1646× |
| 1,025 | Server decode | 1,178.20 | 1,011.70 | 1.1097× | 7/8 | 1.2609× | 1.0824× | 1.1627× |
| 1,537 | First to last token | 1,276.00 | 1,018.05 | 1.3021× | 8/8 | 1.3166× | 1.2677× | 1.2735× |
| 1,537 | First token | 42.77 | 35.91 | 1.1905× | 8/8 | 1.1583× | 1.2888× | 1.2481× |
| 1,537 | Complete request | 1,319.52 | 1,053.54 | 1.3014× | 8/8 | 1.3117× | 1.2685× | 1.2723× |
| 1,537 | Server decode | 1,277.73 | 1,018.18 | 1.3020× | 8/8 | 1.3164× | 1.2676× | 1.2732× |
| 1,793 | First to last token | 1,461.77 | 1,158.39 | 1.2055× | 6/8 | 1.1810× | 1.4162× | 1.1951× |
| 1,793 | First token | 82.22 | 45.61 | 1.8568× | 7/8 | 1.2741× | 2.3281× | 2.1621× |
| 1,793 | Complete request | 1,542.81 | 1,209.80 | 1.2497× | 7/8 | 1.1999× | 1.4338× | 1.2289× |
| 1,793 | Server decode | 1,463.25 | 1,161.35 | 1.2021× | 6/8 | 1.1805× | 1.4141× | 1.1936× |

Generation rate from the first delivered token to the last. Each rate divides 31 by the corresponding median duration in seconds. This excludes the first token and initial prompt processing.

| Prompt | A tokens/s | B tokens/s |
| ---: | ---: | ---: |
| 1,025 | 26.31 | 30.67 |
| 1,537 | 24.29 | 30.45 |
| 1,793 | 21.21 | 26.76 |

First-to-last ratios in pair order

- 1,025 tokens — 1.1290×, 1.0904×, 1.0742×, 1.0863×, 1.1584×, 1.3950×, 1.3893×, 0.9678×
- 1,537 tokens — 1.3372×, 1.0115×, 1.3009×, 1.3032×, 1.2344×, 1.1997×, 1.3300×, 1.5702×
- 1,793 tokens — 1.1929×, 1.4569×, 0.9744×, 1.1692×, 1.6310×, 1.2181×, 0.8237×, 1.3754×
