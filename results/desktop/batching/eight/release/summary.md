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
