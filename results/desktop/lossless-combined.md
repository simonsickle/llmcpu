# Bitwise checks for CPU matrix operations

The baseline uses the original weight layouts. All variants process the same prefix then feed the same 64 continuation tokens, one at a time. The checker hashes every FP32 score, including losing vocabulary entries, and requires evidence that each requested kernel ran. The reported comparisons use the stored GGUF as their starting point.

Upper omits the zero low halves of eligible FP32 weights and restores them before arithmetic. Palette and palette5 store Q8_0 and Q5_0 experts with reversible lookup tables. Palettes includes both. Compact adds upper to palette. Compact-all adds upper to both. Joint8 combines upper with one dictionary per Q8_0 expert for both coefficients and scales. Joint includes Q5_0 as well. BF12 stores BF16 high bytes with reversible lookup tables.

Regrouped prompt sums and vocabulary screening are disabled.

| Model | Prefix | Layout | Scores | Changed rows | Changed top IDs |
|---|---:|---|---:|---:|---:|
| inkling2 | 32 | cpu-compact | 12,803,712 | 0 | 0 |
| inkling2 | 32 | cpu-joint8 | 12,803,712 | 0 | 0 |
| inkling2 | 32 | cpu-joint | 12,803,712 | 0 | 0 |
| inkling2 | 248 | cpu-compact | 12,803,712 | 0 | 0 |
| inkling2 | 248 | cpu-joint8 | 12,803,712 | 0 | 0 |
| inkling2 | 248 | cpu-joint | 12,803,712 | 0 | 0 |
| inkling2 | 509 | cpu-compact | 12,803,712 | 0 | 0 |
| inkling2 | 509 | cpu-joint8 | 12,803,712 | 0 | 0 |
| inkling2 | 509 | cpu-joint | 12,803,712 | 0 | 0 |
| qwen4 | 32 | cpu-upper | 15,892,480 | 0 | 0 |
| qwen4 | 32 | cpu-bf12 | 15,892,480 | 0 | 0 |
| qwen4 | 32 | cpu-upper-bf12 | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-upper | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-bf12 | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-upper-bf12 | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-upper | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-bf12 | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-upper-bf12 | 15,892,480 | 0 | 0 |

All 258,265,728 paired scores matched bit for bit. Layouts at a given prefix reuse the same reference logits. The results cover these prompts, models and CPU build.
