# Fragmented CPU slots

## Paired HTTP results

Each time covers one complete workload on an already running eight-slot server. A ratio above one means the enabled arm finished sooner. Ratios use matched pairs. The two times and graph counts use separate medians.

| Build | Model | Queue | IDs | Default s | Gaps s | Ratio | Wins | Calls A / B | A first | B first |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Rows v3](raw/gap62-rows-granite-time6-v3.json.gz) | granite-moe | sparse | 190 | 3.687 | 2.896 | 1.284 | 6/6 | 190 / 90.5 | 1.291 | 1.277 |
| [Rows v3](raw/gap62-rows-granite-time6-v3.json.gz) | granite-moe | contiguous | 73 | 1.092 | 1.002 | 1.095 | 5/6 | 25.5 / 19 | 1.026 | 1.348 |
| [Rows v3](raw/gap62-rows-granite-time6-v3.json.gz) | granite-moe | refill | 67 | 1.218 | 0.828 | 1.620 | 6/6 | 67 / 25 | 1.642 | 1.326 |
| [Rows v3](raw/gap62-rows-q3-time6-v3.json.gz) | qwen3-0.6b | sparse | 190 | 7.087 | 4.787 | 1.493 | 6/6 | 190 / 90.5 | 1.502 | 1.394 |
| [Rows v3](raw/gap62-rows-q3-time6-v3.json.gz) | qwen3-0.6b | contiguous | 73 | 1.611 | 1.402 | 1.125 | 4/6 | 25 / 19 | 1.125 | 1.124 |
| [Rows v3](raw/gap62-rows-q3-time6-v3.json.gz) | qwen3-0.6b | refill | 67 | 2.167 | 1.170 | 1.808 | 6/6 | 67 / 25 | 1.677 | 2.308 |

### Request latency

Each cell is default / gaps in milliseconds. The table shows the median across launches of each launch’s request median or 95th percentile.

| Build | Model | Queue | First ID | Complete | First ID p95 | Complete p95 |
|---|---|---|---:|---:|---:|---:|
| Rows v3 | granite-moe | sparse | 140.7 / 136.0 | 517.6 / 400.7 | 263.4 / 295.8 | 713.0 / 581.4 |
| Rows v3 | granite-moe | contiguous | 355.1 / 333.2 | 1013.8 / 961.9 | 605.8 / 592.1 | 1086.5 / 1002.2 |
| Rows v3 | granite-moe | refill | 141.7 / 136.5 | 1124.7 / 788.7 | 269.7 / 260.3 | 1217.6 / 827.5 |
| Rows v3 | qwen3-0.6b | sparse | 244.1 / 249.6 | 988.5 / 675.1 | 474.1 / 451.4 | 1345.8 / 919.7 |
| Rows v3 | qwen3-0.6b | contiguous | 493.0 / 493.1 | 1484.4 / 1331.4 | 955.2 / 893.7 | 1609.7 / 1401.2 |
| Rows v3 | qwen3-0.6b | refill | 250.2 / 195.7 | 1999.7 / 1091.1 | 362.9 / 404.7 | 2167.0 / 1170.0 |

## Full-vocabulary checks

Calls count executed graphs across the entire score trial, including reset probes. The three columns distinguish one slot, eight slots with the flag unset, and eight with it enabled. Gap widths count only graphs that actually used separated slot IDs. Graph counts alone cannot establish a speedup.

| Build | Model | Trial | ISA | FP32 values per arm | Solo | Default | Gaps | Gap widths | Verdict |
|---|---|---|---|---:|---:|---:|---:|---|---|
| Stride pilot | granite-moe | [smoke](raw/gap62-stride-granite-smoke.json.gz) | default | 3,391,695 | 69 | 63 | 46 | 2, 3 | PASS |
| Stride pilot | granite-moe | [full](raw/gap62-stride-granite-full.json.gz) | default | 30,820,185 | 627 | 502 | 357 | 2, 3, 4 | PASS |
| Stride pilot | qwen3-0.6b | [smoke](raw/gap62-stride-q3-smoke.json.gz) | default | 10,483,584 | 69 | 64 | 46 | 2, 3 | PASS |
| Stride pilot | qwen3-0.6b | [full](raw/gap62-stride-q3-full.json.gz) | default | 95,263,872 | 627 | 502 | 350 | 2, 3, 4 | PASS |
| Rows pilot | granite-moe | [smoke](raw/gap62-rows-granite-smoke.json.gz) | default | 3,391,695 | 69 | 64 | 33 | 3 | PASS |
| Rows pilot | granite-moe | [full](raw/gap62-rows-granite-full.json.gz) | default | 30,820,185 | 627 | 505 | 272 | 2, 3, 4, 5, 6, 7 | PASS |
| Rows pilot | qwen3-0.6b | [smoke](raw/gap62-rows-q3-smoke.json.gz) | default | 10,483,584 | 69 | 64 | 36 | 2, 3 | PASS |
| Rows pilot | qwen3-0.6b | [full](raw/gap62-rows-q3-full.json.gz) | default | 95,263,872 | 627 | 503 | 274 | 2, 3, 4, 5, 6, 7 | PASS |
| Rows v3 | granite-moe | [smoke](raw/gap62-rows-granite-smoke-v3.json.gz) | default | 3,391,695 | 69 | 64 | 36 | 2, 3 | PASS |
| Rows v3 | granite-moe | [full](raw/gap62-rows-granite-full-v3.json.gz) | default | 30,820,185 | 627 | 506 | 273 | 2, 3, 4, 5, 6, 7 | PASS |
| Rows v3 | granite-moe | [full](raw/gap62-rows-granite-full-v3-avx2.json.gz) | AVX2 | 30,820,185 | 627 | 501 | 275 | 2, 3, 4, 5, 6, 7 | PASS |
| Rows v3 | qwen3-0.6b | [smoke](raw/gap62-rows-q3-smoke-v3.json.gz) | default | 10,483,584 | 69 | 64 | 36 | 2, 3 | PASS |
| Rows v3 | qwen3-0.6b | [full](raw/gap62-rows-q3-full-v3.json.gz) | default | 95,263,872 | 627 | 503 | 279 | 2, 3, 4, 5, 6, 7 | PASS |
| Rows v3 | qwen3-0.6b | [full](raw/gap62-rows-q3-full-v3-avx2.json.gz) | AVX2 | 95,263,872 | 627 | 505 | 276 | 2, 3, 4, 5, 6, 7 | PASS |

One-slot token IDs and score traces matched across builds for each shared model, trial and ISA setting.

[Protocol and limitations](README.md) · [Capture records](captures.json)
