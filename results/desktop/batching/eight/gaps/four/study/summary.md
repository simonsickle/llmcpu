# Four-slot CPU results

## Full-vocabulary checks

Each row compares one slot, the default four-slot scheduler and indexed grouping on identical requests, model, cache capacity and weight layout. All shown trials matched on the generated IDs and every pre-sampling FP32 logit row digest. The eight naturally stopping chats also matched on text digests, lengths and stop reasons.

The counts include isolated probes. EOS counts refer to the eight chats. Calls count graphs across the entire score run. They do not measure speed.

| Model | Weights | ISA | Cells | Prompt IDs | Output IDs | EOS | FP32 values per arm | Solo calls | Default | Indexed | Masks |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [granite-moe](raw/four64-granite-mapped-auto-scores.json.gz) | mapped | auto | 256 | 653 | 260 | 4 | 12,780,300 | 260 | 188 | 159 | 15/15 |
| [granite-moe](raw/four64-granite-mapped-auto-scores.json.gz) | mapped | auto | 512 | 2,639 | 352 | 4 | 17,302,560 | 352 | 271 | 215 | 15/15 |
| [granite-moe](raw/four64-granite-mapped-avx2-scores.json.gz) | mapped | avx2 | 256 | 653 | 260 | 4 | 12,780,300 | 260 | 190 | 155 | 15/15 |
| [granite-moe](raw/four64-granite-mapped-avx2-scores.json.gz) | mapped | avx2 | 512 | 2,639 | 352 | 4 | 17,302,560 | 352 | 276 | 216 | 15/15 |
| [granite-moe](raw/four64-granite-repack-auto-scores.json.gz) | repack | auto | 256 | 653 | 267 | 4 | 13,124,385 | 267 | 191 | 155 | 15/15 |
| [granite-moe](raw/four64-granite-repack-auto-scores.json.gz) | repack | auto | 512 | 2,639 | 359 | 4 | 17,646,645 | 359 | 273 | 217 | 15/15 |
| [granite-moe](raw/four64-granite-repack-avx2-scores.json.gz) | repack | avx2 | 256 | 653 | 267 | 4 | 13,124,385 | 267 | 193 | 162 | 15/15 |
| [granite-moe](raw/four64-granite-repack-avx2-scores.json.gz) | repack | avx2 | 512 | 2,639 | 359 | 4 | 17,646,645 | 359 | 272 | 219 | 15/15 |
| [qwen3-0.6b](raw/four64-q3-mapped-auto-scores.json.gz) | mapped | auto | 256 | 680 | 266 | 4 | 40,414,976 | 266 | 191 | 156 | 15/15 |
| [qwen3-0.6b](raw/four64-q3-mapped-auto-scores.json.gz) | mapped | auto | 512 | 2,666 | 358 | 4 | 54,393,088 | 358 | 269 | 218 | 15/15 |
| [qwen3-0.6b](raw/four64-q3-mapped-avx2-scores.json.gz) | mapped | avx2 | 256 | 680 | 266 | 4 | 40,414,976 | 266 | 185 | 161 | 15/15 |
| [qwen3-0.6b](raw/four64-q3-mapped-avx2-scores.json.gz) | mapped | avx2 | 512 | 2,666 | 358 | 4 | 54,393,088 | 358 | 275 | 219 | 15/15 |
| [qwen3-0.6b](raw/four64-q3-repack-auto-scores.json.gz) | repack | auto | 256 | 680 | 266 | 4 | 40,414,976 | 266 | 188 | 158 | 15/15 |
| [qwen3-0.6b](raw/four64-q3-repack-auto-scores.json.gz) | repack | auto | 512 | 2,666 | 358 | 4 | 54,393,088 | 358 | 267 | 220 | 15/15 |
| [qwen3-0.6b](raw/four64-q3-repack-avx2-scores.json.gz) | repack | avx2 | 256 | 680 | 266 | 4 | 40,414,976 | 266 | 190 | 159 | 15/15 |
| [qwen3-0.6b](raw/four64-q3-repack-avx2-scores.json.gz) | repack | avx2 | 512 | 2,666 | 358 | 4 | 54,393,088 | 358 | 275 | 218 | 15/15 |

## Crossing position 255

In the 512-cell runs all eight boundary requests progressed from position 255 to 256. Every observed row at position 256 or later ran alone. The last column counts graphs on slots 0, 2 and 3 after slot 1 finished a request beyond position 255. The previous slot's physical storage is checked independently by the [native fixtures](../README.md).

| Model | Weights | ISA | Requests indexed at 255 | Late singleton rows | Full 0/2/3 graphs |
|---|---|---|---:|---:|---:|
| granite-moe | mapped | auto | 4 | 22 | 5 |
| granite-moe | mapped | avx2 | 4 | 22 | 4 |
| granite-moe | repack | auto | 4 | 22 | 5 |
| granite-moe | repack | avx2 | 4 | 22 | 4 |
| qwen3-0.6b | mapped | auto | 4 | 22 | 4 |
| qwen3-0.6b | mapped | avx2 | 4 | 22 | 4 |
| qwen3-0.6b | repack | auto | 4 | 22 | 4 |
| qwen3-0.6b | repack | avx2 | 4 | 22 | 4 |

### One-slot references

The 256-cell and 512-cell references match on every shared input. For each model and cache size, the following table counts distinct reference hashes across the weight and ISA profiles shown above. Comparing different kernel or weight layouts is separate from the scheduler comparison within each row.

| Model | Cells | Profiles | Distinct response streams | Distinct FP32 streams |
|---|---:|---:|---:|---:|
| granite-moe | 256 | 4 | 2 | 2 |
| granite-moe | 512 | 4 | 2 | 2 |
| qwen3-0.6b | 256 | 4 | 1 | 1 |
| qwen3-0.6b | 512 | 4 | 1 | 1 |

[Method and limitations](README.md) · [Capture index](captures.json)
