# Bitwise checks for CPU matrix operations

The baseline uses the original weight layouts. All variants process the same prefix then feed the same 64 continuation tokens, one at a time. The checker hashes every FP32 score, including losing vocabulary entries, and requires evidence that each requested kernel ran. The reported comparisons use the stored GGUF as their starting point.

Reuse visits consecutive output strips for the same 32-token input panel. Workers keep the last prepared panel within one matrix call. Reuse16 and reuse32 also give E-cores groups of 16 or 32 output rows, while P-cores can claim up to 64 rows at once. Each trace requires an actual reuse.

Regrouped prompt sums and vocabulary screening are disabled.

| Model | Prefix | Layout | Scores | Changed rows | Changed top IDs |
|---|---:|---|---:|---:|---:|
| qwen4 | 2041 | cpu-op-reuse | 15,892,480 | 0 | 0 |
| qwen4 | 2041 | cpu-op-reuse16 | 15,892,480 | 0 | 0 |
| qwen4 | 2041 | cpu-op-reuse32 | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-op-reuse | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-op-reuse16 | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-op-reuse32 | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-op-reuse | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-op-reuse16 | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-op-reuse32 | 15,892,480 | 0 | 0 |

All 143,032,320 paired scores matched bit for bit. Layouts at a given prefix reuse the same reference logits. The results cover these prompts, models and CPU build.
