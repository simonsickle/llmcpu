# Qwen3 4B paired attention beyond 4,096 keys

[Method](README.md) · [Native checks](native.log) · [Build](build.json) · [Statistics](captures.json)

A uses paired attention up to 4,096 keys. B allows pairing through 8,192 keys. Both use the same mapped Q4_K_M weights and three Linux workers.

[Score proof](raw/long158-check.json.gz) · [Log](raw/long158-check.log.gz)

All five requests per setting matched on output IDs, text and full vocabulary digests. Each row below counts work for one setting. Cached positions include repeated prompts.

| Phase | Requests | Prompt IDs evaluated | Cached IDs | Generated IDs | FP32 values checked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Score check | 5 | 7,427 | 19,200 | 85 | 12,914,560 |
| Timing run including setup requests | 21 | 7,443 | 109,312 | 357 | 0 |

[Timing pairs](raw/long158-time.json.gz) · [Log](raw/long158-time.log.gz)

Each timed request reuses all but one input token. The first-to-last interval covers 16 generation steps. Complete requests include the first token. Times are medians in milliseconds. Ratios divide A time by B time within each pair. Values above one favor B. The order columns split those pairs by which setting ran first. Overall divides the sums of all eight times per setting.

| Prompt | Interval | A ms | B ms | Median paired ratio | B wins | A first | B first | Overall |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,097 | First to last token | 2,967.10 | 2,184.16 | 1.3514× | 8/8 | 1.2450× | 1.3859× | 1.3204× |
| 4,097 | First token | 191.02 | 151.63 | 1.3913× | 6/8 | 1.1452× | 1.4110× | 1.2471× |
| 4,097 | Complete request | 3,166.30 | 2,341.70 | 1.3419× | 8/8 | 1.2344× | 1.3950× | 1.3158× |
| 4,097 | Server decode | 2,968.55 | 2,184.09 | 1.3537× | 8/8 | 1.2472× | 1.3871× | 1.3219× |
| 7,169 | First to last token | 4,399.86 | 2,811.26 | 1.5555× | 8/8 | 1.6406× | 1.4575× | 1.5275× |
| 7,169 | First token | 267.65 | 171.32 | 1.5556× | 8/8 | 1.3302× | 1.7078× | 1.5129× |
| 7,169 | Complete request | 4,652.84 | 2,981.34 | 1.5603× | 8/8 | 1.6136× | 1.4739× | 1.5265× |
| 7,169 | Server decode | 4,399.84 | 2,812.56 | 1.5559× | 8/8 | 1.6397× | 1.4578× | 1.5276× |

Generation rate from the first delivered token to the last. Each rate divides 16 by the corresponding median duration in seconds. This excludes the first token and initial prompt processing.

| Prompt | A tokens/s | B tokens/s |
| ---: | ---: | ---: |
| 4,097 | 5.39 | 7.33 |
| 7,169 | 3.64 | 5.69 |

First-to-last ratios in pair order

- 4,097 tokens — 1.3305×, 1.2211×, 1.4296×, 1.5092×, 1.3722×, 1.1594×, 1.1492×, 1.3997×
- 7,169 tokens — 1.6630×, 1.5215×, 1.4895×, 1.5895×, 1.2552×, 1.6827×, 1.6181×, 1.4256×
