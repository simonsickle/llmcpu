# Bitwise checks for CPU matrix operations

The baseline uses the original weight layouts. All variants process the same prefix then feed the same 64 continuation tokens, one at a time. The checker hashes every FP32 score, including losing vocabulary entries, and requires evidence that each requested kernel ran. The reported comparisons use the stored GGUF as their starting point.

Depth computes the weighted combination of prior Inkling states without copying them. Conv accumulates four successive convolution inputs in registers. RMS also requires both endpoints of an error interval to round to the same float before accepting a parallel sum of squares. Short uses the same fused projections and omits zero low bits from eligible weights during decode. Router takes the minimum of eight independent maxima, selects every score at or above it, and uses the original full sort if any winning order is ambiguous. Delta combines a recurrent state update with the next token’s key projection. The order of the individual FP32 dot products stays fixed.

Regrouped prompt sums and vocabulary screening are disabled.

| Model | Prefix | Layout | Scores | Changed rows | Changed top IDs |
|---|---:|---|---:|---:|---:|
| inkling2 | 32 | cpu-op-router | 12,803,712 | 0 | 0 |
| inkling2 | 32 | cpu-op-depth+conv+rms+short+router | 12,803,712 | 0 | 0 |
| inkling2 | 248 | cpu-op-router | 12,803,712 | 0 | 0 |
| inkling2 | 248 | cpu-op-depth+conv+rms+short+router | 12,803,712 | 0 | 0 |
| inkling2 | 509 | cpu-op-router | 12,803,712 | 0 | 0 |
| inkling2 | 509 | cpu-op-depth+conv+rms+short+router | 12,803,712 | 0 | 0 |
| qwen4 | 32 | cpu-op-router | 15,892,480 | 0 | 0 |
| qwen4 | 32 | cpu-op-rms+delta+router | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-op-router | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-op-rms+delta+router | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-op-router | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-op-rms+delta+router | 15,892,480 | 0 | 0 |

All 172,177,152 paired scores matched bit for bit. Layouts at a given prefix reuse the same reference logits. The results cover these prompts, models and CPU build.
