# GPT-OSS 20B prompt processing on three CPU workers

[Method](README.md) · [Build](build.json) · [Native checks](native.log) · [Statistics](captures.json)

A uses the normal mapped MXFP4 path. B permits the three-row kernel for experts with at least 32 positions. All corresponding outputs matched on token IDs and text digests within each CPU path. Score checks matched at every generated position. Totals cover one setting, including warm-up. First use identifies the prompt length at which the server first reported B’s kernel.

| Run | Log | Requests | Input IDs | Output IDs | FP32 values checked | First use |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [AVX-512 check](raw/mx205-check.json.gz) | [Log](raw/mx205-check.log.gz) | 3 | 911 | 24 | 4,826,112 | 128 |
| [AVX2 check](raw/mx205-avx2.json.gz) | [Log](raw/mx205-avx2.log.gz) | 2 | 272 | 4 | 804,352 | None |
| [Timing](raw/mx205-time.json.gz) | [Log](raw/mx205-time.log.gz) | 15 | 6,281 | 120 | 0 | 128 |

## Repeated requests without prompt reuse

Rates divide the input length by median server prompt time in seconds. First-token waits start at request submission. Both servers were already running.

| Prompt | A tokens/s | B tokens/s | A first token, s | B first token, s |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 19.69 | 20.42 | 6.504 | 6.277 |
| 767 | 26.82 | 29.63 | 28.604 | 25.893 |

Times are separate medians in milliseconds. Ratios divide A time by B time within each pair. Above one favors B. Order columns split those paired medians by request order. Overall divides the sums of all six times for each setting.

| Prompt | Interval | A ms | B ms | Paired ratio | B wins | A first | B first | Overall |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | First token | 6,504.33 | 6,276.93 | 1.0907× | 3/6 | 0.9587× | 1.2410× | 1.4625× |
| 128 | Server prompt | 6,499.35 | 6,267.62 | 1.0911× | 3/6 | 0.9591× | 1.2434× | 1.4628× |
| 128 | Complete request | 12,663.11 | 11,788.92 | 1.1070× | 4/6 | 1.0529× | 1.2709× | 1.2803× |
| 128 | First to last token | 5,765.91 | 5,511.42 | 0.9439× | 2/6 | 0.9759× | 0.9118× | 1.0644× |
| 128 | Server decode | 5,766.89 | 5,518.35 | 0.9443× | 2/6 | 0.9755× | 0.9131× | 1.0644× |
| 767 | First token | 28,603.81 | 25,893.05 | 1.1474× | 5/6 | 1.2226× | 1.0326× | 1.1378× |
| 767 | Server prompt | 28,598.78 | 25,885.35 | 1.1474× | 5/6 | 1.2230× | 1.0327× | 1.1378× |
| 767 | Complete request | 39,343.99 | 35,920.76 | 1.1172× | 5/6 | 1.1417× | 1.0038× | 1.1071× |
| 767 | First to last token | 10,345.59 | 9,901.22 | 1.0239× | 3/6 | 1.1162× | 0.9316× | 1.0257× |
| 767 | Server decode | 10,346.06 | 9,902.29 | 1.0239× | 3/6 | 1.1160× | 0.9318× | 1.0257× |

These are complete model requests. Weights can move in and out of memory between requests. The kernel’s first-use marker cannot measure its share of the work.
