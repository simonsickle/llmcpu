# Eight-slot candidate measurements

The two parallel policies each matched the single-slot reference across 2,192 output positions and 221,526,327 FP32 scores. These counts include repeated workloads. The [protocol](README.md) explains all three policies. The tables exclude the warm-up and reset requests.

## Score checks

Calls include the separate prefill for each prompt. Widths refer to the number of simultaneous output rows in one call. A prompt contributes one row. Each FP32 count covers a complete vocabulary vector for every sampled ID in one arm. The same positions are checked against the single-slot reference in both parallel arms.

| Model | Workload | Requests | Prompt IDs | Output IDs | Scores per arm | Calls 1 / 4 / 8 | Active refills 4 / 8 | Widths at 8 | EOS |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: |
| qwen3-0.6b | [Queue](raw/eight60-queue-q3.json.gz) | 16 | 499 | 184 | 27,956,224 | 184 / 73 / 48 | 12 / 8 | 1, 2, 3, 4, 5, 6, 7, 8 | 0 |
| qwen3-0.6b | [Widths](raw/eight60-widths-q3.json.gz) | 26 | 683 | 300 | 45,580,800 | 300 / 136 / 103 | 19 / 15 | 1, 2, 3, 4, 5, 6, 7, 8 | 0 |
| qwen3-0.6b | [Natural stops](raw/eight60-natural-q3.json.gz) | 16 | 366 | 139 | 21,119,104 | 139 / 63 / 59 | 11 / 8 | 1, 2, 3, 4, 5, 6, 7, 8 | 8 |
| qwen3-0.6b | [Queue AVX2](raw/eight60-queueavx2-q3.json.gz) | 16 | 499 | 184 | 27,956,224 | 184 / 69 / 50 | 12 / 8 | 1, 2, 3, 4, 5, 6, 7, 8 | 0 |
| qwen3-0.6b | [Widths AVX2](raw/eight60-widthsavx2-q3.json.gz) | 26 | 683 | 300 | 45,580,800 | 300 / 135 / 101 | 19 / 15 | 1, 2, 3, 4, 5, 6, 7, 8 | 0 |
| granite-moe | [Queue](raw/eight60-queue-granite.json.gz) | 16 | 546 | 184 | 9,044,520 | 184 / 71 / 51 | 12 / 8 | 1, 2, 3, 6, 8 | 0 |
| granite-moe | [Widths](raw/eight60-widths-granite.json.gz) | 26 | 749 | 300 | 14,746,500 | 300 / 134 / 102 | 19 / 15 | 1, 2, 3, 4, 5, 6, 7, 8 | 0 |
| granite-moe | [Natural stops](raw/eight60-natural-granite.json.gz) | 16 | 315 | 117 | 5,751,135 | 117 / 58 / 65 | 11 / 8 | 1, 2, 3, 4, 5, 6, 8 | 8 |
| granite-moe | [Queue AVX2](raw/eight60-queueavx2-granite.json.gz) | 16 | 546 | 184 | 9,044,520 | 184 / 72 / 49 | 12 / 8 | 1, 2, 3, 4, 5, 6, 7, 8 | 0 |
| granite-moe | [Widths AVX2](raw/eight60-widthsavx2-granite.json.gz) | 26 | 749 | 300 | 14,746,500 | 300 / 144 / 104 | 19 / 15 | 1, 2, 3, 4, 5, 6, 7, 8 | 0 |

The fixed queue and widths diagnostic suppress EOS. Their first 16 prompts and IDs overlap. Active refills count prompt starts in a previously used slot while a different slot is still live.

## Separate reference comparisons

The [historical control](../README.md) comes from an earlier binary. Automatic and AVX2 refer to dispatch on the same host. Each fraction counts identical complete ID streams or identical pre-sampling score vectors divided by the number compared. If delivery differs and only a stream digest is available, just the first score vector has verified shared history.

| Model | Current solo | Comparison | ID streams | FP32 rows |
| --- | --- | --- | ---: | ---: |
| qwen3-0.6b | Queue | Historical solo | 16/16 | 184/184 |
| qwen3-0.6b | Widths | Historical solo | 26/26 | 300/300 |
| qwen3-0.6b | Queue AVX2 | Historical solo | 16/16 | 184/184 |
| qwen3-0.6b | Queue AVX2 | Automatic solo | 16/16 | 184/184 |
| qwen3-0.6b | Widths AVX2 | Automatic solo | 26/26 | 300/300 |
| granite-moe | Queue | Historical solo | 16/16 | 184/184 |
| granite-moe | Widths | Historical solo | 26/26 | 300/300 |
| granite-moe | Queue AVX2 | Historical solo | 16/16 | 184/184 |
| granite-moe | Queue AVX2 | Automatic solo | 16/16 | 184/184 |
| granite-moe | Widths AVX2 | Historical solo | 26/26 | 300/300 |
| granite-moe | Widths AVX2 | Automatic solo | 26/26 | 300/300 |

## Whole-command checks

| Model | Requests per command | Generated IDs | Natural EOS | Commands yielding identical output bytes |
| --- | ---: | ---: | ---: | ---: |
| [qwen3-0.6b](raw/eight60-cli-q3.json.gz) | 11 | 100 | 4 | 3 |
| [granite-moe](raw/eight60-cli-granite.json.gz) | 11 | 99 | 5 | 3 |

## qwen3-0.6b · 6 rotations

[Timing data](raw/eight60-time6-q3.json.gz) · [Score proof](raw/eight60-queue-q3.json.gz) · [Original console](raw/eight60-time6-q3.log.gz)

Queue time and throughput use separate medians across launches. First ID and request latency start at HTTP submission. The 95th percentile of finish time starts at the common queue release. Request-level statistics pool all launches of the policy.

| Slots | Queue ms | IDs/s | Calls | Live refills | First ID ms | Request ms | P95 finish ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6249.58 | 29.47 | 184 | 0 | 112.70 | 371.74 | 6573.82 |
| 4 | 3999.99 | 46.02 | 76.5 | 12 | 258.54 | 903.96 | 4090.29 |
| 8 | 3532.51 | 52.10 | 53.5 | 8 | 494.23 | 1746.30 | 3935.81 |

An eight-row graph was observed in 6 of 6 eight-slot launches. Each ratio divides the control queue time by the matching eight-slot time. The two order columns show median ratios and pair counts.

| Control slots | Median paired ratio | Eight-slot wins | Control earlier | Eight earlier |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.8083× | 6/6 | 1.6372× (3) | 2.0663× (3) |
| 4 | 1.1075× | 6/6 | 1.0122× (3) | 1.2174× (3) |

| Rotation | Launch order | 1 slot ms | 4 slots ms | 8 slots ms | 1 vs 8 | 4 vs 8 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 → 4 → 8 | 5976.18 | 4087.86 | 4038.40 | 1.4798× | 1.0122× |
| 2 | 4 → 8 → 1 | 7695.32 | 3622.45 | 3590.61 | 2.1432× | 1.0089× |
| 3 | 8 → 1 → 4 | 6066.92 | 3912.12 | 2936.15 | 2.0663× | 1.3324× |
| 4 | 8 → 4 → 1 | 5206.91 | 4090.29 | 3474.40 | 1.4987× | 1.1773× |
| 5 | 4 → 1 → 8 | 6581.55 | 3450.23 | 3325.02 | 1.9794× | 1.0377× |
| 6 | 1 → 8 → 4 | 6432.24 | 4782.85 | 3928.80 | 1.6372× | 1.2174× |

## granite-moe · 6 rotations

[Timing data](raw/eight60-time6-granite.json.gz) · [Score proof](raw/eight60-queue-granite.json.gz) · [Original console](raw/eight60-time6-granite.log.gz)

Queue time and throughput use separate medians across launches. First ID and request latency start at HTTP submission. The 95th percentile of finish time starts at the common queue release. Request-level statistics pool all launches of the policy.

| Slots | Queue ms | IDs/s | Calls | Live refills | First ID ms | Request ms | P95 finish ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3968.96 | 46.39 | 184 | 0 | 93.75 | 232.36 | 3897.25 |
| 4 | 2986.60 | 61.61 | 74 | 11.5 | 199.22 | 697.22 | 3038.47 |
| 8 | 2542.60 | 72.41 | 54.5 | 8 | 313.78 | 1205.57 | 2637.03 |

An eight-row graph was observed in 6 of 6 eight-slot launches. Each ratio divides the control queue time by the matching eight-slot time. The two order columns show median ratios and pair counts.

| Control slots | Median paired ratio | Eight-slot wins | Control earlier | Eight earlier |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.5813× | 6/6 | 1.5210× (3) | 1.6416× (3) |
| 4 | 1.1673× | 6/6 | 1.2381× (3) | 1.0965× (3) |

| Rotation | Launch order | 1 slot ms | 4 slots ms | 8 slots ms | 1 vs 8 | 4 vs 8 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 → 4 → 8 | 3816.87 | 3050.46 | 2119.19 | 1.8011× | 1.4395× |
| 2 | 4 → 8 → 1 | 4077.70 | 2692.50 | 2484.02 | 1.6416× | 1.0839× |
| 3 | 8 → 1 → 4 | 3860.22 | 2795.80 | 2705.53 | 1.4268× | 1.0334× |
| 4 | 8 → 4 → 1 | 4208.78 | 2980.22 | 2307.88 | 1.8237× | 1.2913× |
| 5 | 4 → 1 → 8 | 3687.60 | 3220.51 | 2601.18 | 1.4177× | 1.2381× |
| 6 | 1 → 8 → 4 | 4151.68 | 2992.97 | 2729.65 | 1.5210× | 1.0965× |
