# Bitwise checks for CPU matrix operations

The baseline uses the original weight layouts. All variants process the same prefix then feed the same 64 continuation tokens, one at a time. The checker hashes every FP32 score, including losing vocabulary entries, and requires evidence that each requested kernel ran. The reported comparisons use the stored GGUF as their starting point.

Depth computes the weighted combination of prior Inkling states without copying them.

Regrouped prompt sums and vocabulary screening are disabled.

| Model | Prefix | Layout | Scores | Changed rows | Changed top IDs |
|---|---:|---|---:|---:|---:|
| inkling2 | 32 | cpu-op-depth | 12,803,712 | 0 | 0 |
| inkling2 | 248 | cpu-op-depth | 12,803,712 | 0 | 0 |
| inkling2 | 509 | cpu-op-depth | 12,803,712 | 0 | 0 |

All 38,411,136 paired scores matched bit for bit. Layouts at a given prefix reuse the same reference logits. The results cover these prompts, models and CPU build.
