# Bitwise checks for CPU matrix operations

The baseline uses the original weight layouts. All variants process the same prefix then feed the same 64 continuation tokens, one at a time. The checker hashes every FP32 score, including losing vocabulary entries, and requires evidence that each requested kernel ran. The reported comparisons use the stored GGUF as their starting point.

Upper omits the zero low halves of eligible FP32 weights and restores them before arithmetic. Joint8 combines upper with one dictionary per Q8_0 expert for both coefficients and scales. Joint includes Q5_0 as well. Routed8 and routed also use the corresponding joint dictionaries on groups of prompt tokens.

Regrouped prompt sums and vocabulary screening are disabled.

| Model | Prefix | Layout | Scores | Changed rows | Changed top IDs |
|---|---:|---|---:|---:|---:|
| inkling2 | 32 | cpu-joint8 | 12,803,712 | 0 | 0 |
| inkling2 | 32 | cpu-routed8 | 12,803,712 | 0 | 0 |
| inkling2 | 32 | cpu-routed | 12,803,712 | 0 | 0 |
| inkling2 | 248 | cpu-joint8 | 12,803,712 | 0 | 0 |
| inkling2 | 248 | cpu-routed8 | 12,803,712 | 0 | 0 |
| inkling2 | 248 | cpu-routed | 12,803,712 | 0 | 0 |
| inkling2 | 509 | cpu-joint8 | 12,803,712 | 0 | 0 |
| inkling2 | 509 | cpu-routed8 | 12,803,712 | 0 | 0 |
| inkling2 | 509 | cpu-routed | 12,803,712 | 0 | 0 |

All 115,233,408 paired scores matched bit for bit. Layouts at a given prefix reuse the same reference logits. The results cover these prompts, models and CPU build.
