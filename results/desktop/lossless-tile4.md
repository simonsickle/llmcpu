# Bitwise checks for CPU matrix operations

The baseline uses the original weight layouts. All variants process the same prefix then feed the same 64 continuation tokens, one at a time. The checker hashes every FP32 score, including losing vocabulary entries, and requires evidence that each requested kernel ran. The reported comparisons use the stored GGUF as their starting point.

Fold6 multiplies each signed Q6_K code by its group scale once per prompt tile. Tiles changes the Q4_K work allocation. Both runs use Fold6.

Regrouped prompt sums and vocabulary screening are disabled.

| Model | Prefix | Layout | Scores | Changed rows | Changed top IDs |
|---|---:|---|---:|---:|---:|
| qwen38 | 32 | cpu-tiles-both | 15,892,480 | 0 | 0 |
| qwen38 | 248 | cpu-tiles-both | 15,892,480 | 0 | 0 |
| qwen38 | 509 | cpu-tiles-both | 15,892,480 | 0 | 0 |

All 47,677,440 paired scores matched bit for bit. Layouts at a given prefix reuse the same reference logits. The results cover these prompts, models and CPU build.
