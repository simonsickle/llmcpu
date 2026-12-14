# Bitwise checks for CPU matrix operations

The baseline uses the original weight layouts. All variants process the same prefix then feed the same 64 continuation tokens, one at a time. The checker hashes every FP32 score, including losing vocabulary entries, and requires evidence that each requested kernel ran. The reported comparisons use the stored GGUF as their starting point.

Panel labels specify the maximum rows, tokens and tail jobs per worker for Q8_0. Shape selects the strip by matrix dimensions and input length. Both sides use diagonal packing.

Regrouped prompt sums and vocabulary screening are disabled.

| Model | Prefix | Layout | Scores | Changed rows | Changed top IDs |
|---|---:|---|---:|---:|---:|
| qwen4 | 32 | cpu-panel-128x64x2 | 15,892,480 | 0 | 0 |
| qwen4 | 32 | cpu-panel-64x16x1 | 15,892,480 | 0 | 0 |
| qwen4 | 32 | cpu-panel-shape | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-panel-128x64x2 | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-panel-64x16x1 | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-panel-shape | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-panel-128x64x2 | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-panel-64x16x1 | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-panel-shape | 15,892,480 | 0 | 0 |

All 143,032,320 paired scores matched bit for bit. Layouts at a given prefix reuse the same reference logits. The results cover these prompts, models and CPU build.
