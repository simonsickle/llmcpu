# Bitwise checks for CPU matrix operations

The baseline uses the original weight layouts. All variants process the same prefix then feed the same 64 continuation tokens, one at a time. The checker hashes every FP32 score, including losing vocabulary entries, and requires evidence that each requested kernel ran. The reported comparisons use the stored GGUF as their starting point.

Cores labels give workers per Q4_K expert followed by workers per Q5/Q8 expert. Zero keeps the reference schedule for that format.

Regrouped prompt sums and vocabulary screening are disabled.

| Model | Prefix | Layout | Scores | Changed rows | Changed top IDs |
|---|---:|---|---:|---:|---:|
| inkling2 | 32 | cpu-cores-1x0 | 12,803,712 | 0 | 0 |
| inkling2 | 32 | cpu-cores-0x1 | 12,803,712 | 0 | 0 |
| inkling2 | 32 | cpu-cores-1x1 | 12,803,712 | 0 | 0 |
| inkling2 | 248 | cpu-cores-1x0 | 12,803,712 | 0 | 0 |
| inkling2 | 248 | cpu-cores-0x1 | 12,803,712 | 0 | 0 |
| inkling2 | 248 | cpu-cores-1x1 | 12,803,712 | 0 | 0 |
| inkling2 | 509 | cpu-cores-1x0 | 12,803,712 | 0 | 0 |
| inkling2 | 509 | cpu-cores-0x1 | 12,803,712 | 0 | 0 |
| inkling2 | 509 | cpu-cores-1x1 | 12,803,712 | 0 | 0 |
| qwen4 | 32 | cpu-cores-1x0 | 15,892,480 | 0 | 0 |
| qwen4 | 32 | cpu-cores-2x0 | 15,892,480 | 0 | 0 |
| qwen4 | 32 | cpu-cores-4x0 | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-cores-1x0 | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-cores-2x0 | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-cores-4x0 | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-cores-1x0 | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-cores-2x0 | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-cores-4x0 | 15,892,480 | 0 | 0 |

All 258,265,728 paired scores matched bit for bit. Layouts at a given prefix reuse the same reference logits. The results cover these prompts, models and CPU build.
