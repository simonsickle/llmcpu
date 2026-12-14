# Bitwise checks for CPU matrix operations

The baseline uses the original weight layouts. All variants process the same prefix then feed the same 64 continuation tokens, one at a time. The checker hashes every FP32 score, including losing vocabulary entries, and requires evidence that each requested kernel ran. The reported comparisons use the stored GGUF as their starting point.

Rows distributes RMS normalization across all tensor rows. RMS also requires both endpoints of an error interval to round to the same float before accepting a parallel sum of squares.

Regrouped prompt sums and vocabulary screening are disabled.

| Model | Prefix | Layout | Scores | Changed rows | Changed top IDs |
|---|---:|---|---:|---:|---:|
| qwen38 | 32 | cpu-op-rows | 15,892,480 | 0 | 0 |
| qwen38 | 32 | cpu-op-rms | 15,892,480 | 0 | 0 |
| qwen38 | 248 | cpu-op-rows | 15,892,480 | 0 | 0 |
| qwen38 | 248 | cpu-op-rms | 15,892,480 | 0 | 0 |
| qwen38 | 509 | cpu-op-rows | 15,892,480 | 0 | 0 |
| qwen38 | 509 | cpu-op-rms | 15,892,480 | 0 | 0 |
| qwen4 | 32 | cpu-op-rows | 15,892,480 | 0 | 0 |
| qwen4 | 32 | cpu-op-rms | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-op-rows | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-op-rms | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-op-rows | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-op-rms | 15,892,480 | 0 | 0 |

All 190,709,760 paired scores matched bit for bit. Layouts at a given prefix reuse the same reference logits. The results cover these prompts, models and CPU build.
