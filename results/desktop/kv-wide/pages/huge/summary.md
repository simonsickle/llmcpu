# Transparent huge pages for Qwen3 0.6B attention

[Method](README.md) · [Native checks](native.log) · [Build](build.json) · [Statistics](captures.json)

Both settings use a dedicated 896 MiB KV mapping with three Linux workers. A lets Linux choose page sizes. B adds a transparent huge page hint.

Each check matched on output IDs, text and vocabulary scores within its CPU path. Totals cover one setting and include setup requests. The timing run skips score tracing.

| Run | Log | Requests | Evaluated IDs | Cached IDs | Generated IDs | FP32 values |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [AVX-512 check](raw/huge193-check.json.gz) | [Log](raw/huge193-check.log.gz) | 5 | 7,427 | 19,200 | 85 | 12,914,560 |
| [AVX2 check](raw/huge193-avx2.json.gz) | [Log](raw/huge193-avx2.log.gz) | 5 | 7,427 | 19,200 | 85 | 12,914,560 |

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

Linux reported the following results for B’s huge page request.

- AVX-512 check showed sufficient coverage. The hint was accepted.
- AVX2 check showed sufficient coverage. The hint was accepted.

Both checks met the page coverage thresholds for timing.
