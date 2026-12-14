# Bitwise checks for CPU matrix operations

The baseline uses the original weight layouts. All variants process the same prefix then feed the same 64 continuation tokens, one at a time. The checker hashes every FP32 score, including losing vocabulary entries, and requires evidence that each requested kernel ran. The reported comparisons use the stored GGUF as their starting point.

Depth computes the weighted combination of prior Inkling states without copying them. Planes stores each mixed query as a contiguous matrix for the next operation. Pair normalizes controller inputs directly into the two halves of the projection input. Conv accumulates four successive convolution inputs in registers. RMS also requires both endpoints of an error interval to round to the same float before accepting a parallel sum of squares. Gate fuses two tanh calls with the residual mix. Rank combines the gate with both 64-wide projections. Short uses the same fused projections and omits zero low bits from eligible weights during decode. Index computes tanh with AVX2 after checking all eligible FP32 magnitudes against the local scalar function. Possible exceptions use the scalar call.

Regrouped prompt sums and vocabulary screening are disabled.

| Model | Prefix | Layout | Scores | Changed rows | Changed top IDs |
|---|---:|---|---:|---:|---:|
| inkling2 | 32 | cpu-op-gate+index | 12,803,712 | 0 | 0 |
| inkling2 | 32 | cpu-op-rank+index | 12,803,712 | 0 | 0 |
| inkling2 | 32 | cpu-op-short+index | 12,803,712 | 0 | 0 |
| inkling2 | 32 | cpu-op-depth+planes+conv+rms+pair+short+index | 12,803,712 | 0 | 0 |
| inkling2 | 248 | cpu-op-gate+index | 12,803,712 | 0 | 0 |
| inkling2 | 248 | cpu-op-rank+index | 12,803,712 | 0 | 0 |
| inkling2 | 248 | cpu-op-short+index | 12,803,712 | 0 | 0 |
| inkling2 | 248 | cpu-op-depth+planes+conv+rms+pair+short+index | 12,803,712 | 0 | 0 |
| inkling2 | 509 | cpu-op-gate+index | 12,803,712 | 0 | 0 |
| inkling2 | 509 | cpu-op-rank+index | 12,803,712 | 0 | 0 |
| inkling2 | 509 | cpu-op-short+index | 12,803,712 | 0 | 0 |
| inkling2 | 509 | cpu-op-depth+planes+conv+rms+pair+short+index | 12,803,712 | 0 | 0 |

All 153,644,544 paired scores matched bit for bit. Layouts at a given prefix reuse the same reference logits. The results cover these prompts, models and CPU build.
