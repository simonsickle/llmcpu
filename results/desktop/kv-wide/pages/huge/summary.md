# Transparent huge pages for Qwen3 0.6B attention

[Method](README.md) · [Native checks](native.log) · [Build](build.json) · [Statistics](captures.json)

Both settings use a dedicated 896 MiB KV mapping with three Linux workers. A lets Linux choose page sizes. B adds a transparent huge page hint.

Each check matched on output IDs, text and vocabulary scores within its CPU path. Totals cover one setting and include setup requests. The timing run skips score tracing.

| Run | Log | Requests | Evaluated IDs | Cached IDs | Generated IDs | FP32 values |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [AVX-512 check](raw/huge193-check.json.gz) | [Log](raw/huge193-check.log.gz) | 5 | 7,427 | 19,200 | 85 | 12,914,560 |
| [AVX2 check](raw/huge193-avx2.json.gz) | [Log](raw/huge193-avx2.log.gz) | 5 | 7,427 | 19,200 | 85 | 12,914,560 |
| [Timing](raw/huge193-time.json.gz) | [Log](raw/huge193-time.log.gz) | 21 | 7,443 | 109,312 | 357 | 0 |

## Did Linux allocate huge pages?

Values in MiB show resident KV memory and the subset backed by anonymous huge pages. A range covers uncertainty when Linux merged adjacent regions. Process RSS includes weights. These are snapshots, so allocations between samples can go unobserved.

| Run | Stage | A KV | B KV | A huge | B huge | A process RSS | B process RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AVX-512 check | Ready | 0.00 | 0.00 | 0.00 | 0.00 | 68.4 | 68.6 |
| AVX-512 check | 4,095 | 449.75 | 560.00 | 0.00 | 560.00 | 1141.4 | 1252.0 |
| AVX-512 check | 4,097 | 449.97 | 560.00 | 0.00 | 560.00 | 1142.0 | 1252.4 |
| AVX-512 check | 7,169 | 785.97 | 896.00 | 0.00 | 896.00 | 1480.7 | 1591.0 |
| AVX2 check | Ready | 0.00 | 0.00 | 0.00 | 0.00 | 68.6 | 68.6 |
| AVX2 check | 4,095 | 449.75 | 560.00 | 0.00 | 560.00 | 1141.9 | 1251.8 |
| AVX2 check | 4,097 | 449.97 | 560.00 | 0.00 | 560.00 | 1142.5 | 1252.2 |
| AVX2 check | 7,169 | 785.97 | 896.00 | 0.00 | 896.00 | 1481.2 | 1590.9 |
| Timing | Ready | 0.00 | 0.00 | 0.00 | 0.00 | 68.8 | 68.8 |
| Timing | 4,095 | 449.75 | 560.00 | 0.00 | 560.00 | 1142.0 | 1252.2 |
| Timing | 4,097 | 449.97 | 560.00 | 0.00 | 560.00 | 1142.6 | 1252.6 |
| Timing | 7,169 | 785.97 | 896.00 | 0.00 | 896.00 | 1482.9 | 1592.9 |

Linux reported the following results for B’s huge page request.

- AVX-512 check showed sufficient coverage. The hint was accepted.
- AVX2 check showed sufficient coverage. The hint was accepted.
- Timing showed sufficient coverage. The hint was accepted.

Both checks met the page coverage thresholds for timing.

## Repeated requests

Each timed request reuses all but one input token. The first-to-last interval covers 16 generation steps. Complete requests include the first token. Times are medians in milliseconds. Ratios divide A time by B time within each pair. Values above one favor B. The order columns split those pairs by which setting ran first. Overall divides the sums of all eight times per setting.

| Prompt | Interval | A ms | B ms | Median paired ratio | B wins | A first | B first | Overall |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,097 | First to last token | 615.82 | 576.48 | 1.0342× | 7/8 | 1.0648× | 1.0283× | 1.0415× |
| 4,097 | First token | 40.75 | 42.37 | 0.9715× | 2/8 | 0.9829× | 0.9618× | 0.9692× |
| 4,097 | Complete request | 658.66 | 617.32 | 1.0293× | 7/8 | 1.0633× | 1.0269× | 1.0369× |
| 4,097 | Server decode | 615.82 | 576.44 | 1.0344× | 7/8 | 1.0650× | 1.0284× | 1.0422× |
| 7,169 | First to last token | 959.72 | 932.68 | 1.0251× | 6/8 | 1.0251× | 1.0292× | 1.0175× |
| 7,169 | First token | 59.51 | 58.95 | 1.0095× | 5/8 | 0.9823× | 1.0095× | 0.9934× |
| 7,169 | Complete request | 1,019.78 | 991.93 | 1.0248× | 6/8 | 1.0248× | 1.0283× | 1.0160× |
| 7,169 | Server decode | 959.80 | 932.52 | 1.0249× | 6/8 | 1.0249× | 1.0294× | 1.0175× |

## Setup requests

Each row shows a single wait for the first token in milliseconds during setup. The servers were already running. These observations give context for the warm measurements. A single pair cannot establish a speedup.

| Prompt | Evaluated IDs | A ms | B ms |
| ---: | ---: | ---: | ---: |
| 4,095 | 4,095 | 19,587.55 | 19,100.03 |
| 4,097 | 257 | 1,875.58 | 1,789.94 |
| 7,169 | 3,073 | 27,882.33 | 26,818.32 |
