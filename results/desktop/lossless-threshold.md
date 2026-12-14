# Bitwise checks for CPU matrix operations

The baseline uses the original weight layouts. All variants process the same prefix then feed the same 64 continuation tokens, one at a time. The checker hashes every FP32 score, including losing vocabulary entries, and requires evidence that each requested kernel ran. The reported comparisons use the stored GGUF as their starting point.

Long packs diagonal Q8_0 panels for batches of at least 256 tokens, with 96-block segments for wide matrices. The control uses the standard ordered panel.

Regrouped prompt sums and vocabulary screening are disabled.

| Model | Prefix | Layout | Scores | Changed rows | Changed top IDs |
|---|---:|---|---:|---:|---:|
| qwen4 | 32 | cpu-panel-long | 15,892,480 | 0 | 0 |
| qwen4 | 255 | cpu-panel-long | 15,892,480 | 0 | 0 |
| qwen4 | 256 | cpu-panel-long | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-panel-long | 15,892,480 | 0 | 0 |

All 63,569,920 paired scores matched bit for bit. Layouts at a given prefix reuse the same reference logits. The results cover these prompts, models and CPU build.
