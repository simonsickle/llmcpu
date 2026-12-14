# Bitwise checks for CPU matrix operations

The baseline uses the original weight layouts. All variants process the same prefix then feed the same 64 continuation tokens, one at a time. The checker hashes every FP32 score, including losing vocabulary entries, and requires evidence that each requested kernel ran. The reported comparisons use the stored GGUF as their starting point.

KV widens each cached half-precision vector once for two or three query heads. The attention partitions and per-head FP32 reduction order stay fixed.

Regrouped prompt sums and vocabulary screening are disabled.

| Model | Prefix | Layout | Scores | Changed rows | Changed top IDs |
|---|---:|---|---:|---:|---:|
| inkling2 | 509 | cpu-op-kv | 12,803,712 | 0 | 0 |
| inkling2 | 960 | cpu-op-kv | 12,803,712 | 0 | 0 |
| qwen38 | 509 | cpu-op-kv | 15,892,480 | 0 | 0 |
| qwen38 | 960 | cpu-op-kv | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-op-kv | 15,892,480 | 0 | 0 |
| qwen4 | 960 | cpu-op-kv | 15,892,480 | 0 | 0 |

All 89,177,344 paired scores matched bit for bit. Layouts at a given prefix reuse the same reference logits. The results cover these prompts, models and CPU build.
