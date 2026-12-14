# Bitwise checks for CPU matrix operations

The baseline uses the original weight layouts. All variants process the same prefix then feed the same 64 continuation tokens, one at a time. The checker hashes every FP32 score, including losing vocabulary entries, and requires evidence that each requested kernel ran. The reported comparisons use the stored GGUF as their starting point.

Split pairs nibbles from two Q4_K rows at one input coordinate. A full-byte dot minus the low-nibble dot recovers the other row. Its decode copy includes the same compact scale records.

Regrouped prompt sums and vocabulary screening are disabled.

| Model | Prefix | Layout | Scores | Changed rows | Changed top IDs |
|---|---:|---|---:|---:|---:|
| inkling2 | 31 | cpu-op-split | 12,803,712 | 0 | 0 |
| inkling2 | 248 | cpu-op-split | 12,803,712 | 0 | 0 |
| inkling2 | 509 | cpu-op-split | 12,803,712 | 0 | 0 |
| qwen38 | 31 | cpu-op-split | 15,892,480 | 0 | 0 |
| qwen38 | 248 | cpu-op-split | 15,892,480 | 0 | 0 |
| qwen4 | 31 | cpu-op-split | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-op-split | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-op-split | 15,892,480 | 0 | 0 |

All 117,873,536 paired scores matched bit for bit. Layouts at a given prefix reuse the same reference logits. The results cover these prompts, models and CPU build.
