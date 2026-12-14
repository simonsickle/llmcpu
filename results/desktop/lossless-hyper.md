# Bitwise checks for CPU matrix operations

The baseline uses the original weight layouts. All variants process the same prefix then feed the same 64 continuation tokens, one at a time. The checker hashes every FP32 score, including losing vocabulary entries, and requires evidence that each requested kernel ran. The reported comparisons use the stored GGUF as their starting point.

RMS also requires both endpoints of an error interval to round to the same float before accepting a parallel sum of squares. Streams groups four residual streams in contiguous strips with scalar expf and vector mixing. Sigmoid adds a guarded polynomial and a one-time comparison with the local scalar library on both signs of every binary32 magnitude in [2⁻¹², 32). Delta combines a recurrent state update with the next token’s key projection. The order of the individual FP32 dot products stays fixed.

Regrouped prompt sums and vocabulary screening are disabled.

| Model | Prefix | Layout | Scores | Changed rows | Changed top IDs |
|---|---:|---|---:|---:|---:|
| qwen4 | 32 | cpu-op-streams | 15,892,480 | 0 | 0 |
| qwen4 | 32 | cpu-op-sigmoid | 15,892,480 | 0 | 0 |
| qwen4 | 32 | cpu-op-rms+delta+sigmoid | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-op-streams | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-op-sigmoid | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-op-rms+delta+sigmoid | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-op-streams | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-op-sigmoid | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-op-rms+delta+sigmoid | 15,892,480 | 0 | 0 |

All 143,032,320 paired scores matched bit for bit. Layouts at a given prefix reuse the same reference logits. The results cover these prompts, models and CPU build.
