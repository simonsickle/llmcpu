# Bitwise checks for CPU matrix operations

The baseline uses the original weight layouts. All variants process the same prefix then feed the same 64 continuation tokens, one at a time. The checker hashes every FP32 score, including losing vocabulary entries, and requires evidence that each requested kernel ran. The reported comparisons use the stored GGUF as their starting point.

Pipe keeps each selected Qwen4 expert on one worker through gate, up, activation and down at decode.

Regrouped prompt sums and vocabulary screening are disabled.

| Model | Prefix | Layout | Scores | Changed rows | Changed top IDs |
|---|---:|---|---:|---:|---:|
| qwen4 | 31 | cpu-op-pipe | 15,892,480 | 0 | 0 |
| qwen4 | 248 | cpu-op-pipe | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-op-pipe | 15,892,480 | 0 | 0 |

All 47,677,440 paired scores matched bit for bit. Layouts at a given prefix reuse the same reference logits. The results cover these prompts, models and CPU build.
