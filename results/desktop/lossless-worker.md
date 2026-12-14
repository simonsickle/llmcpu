# Bitwise checks for CPU matrix operations

The baseline uses the original weight layouts. All variants process the same prefix then feed the same 64 continuation tokens, one at a time. The checker hashes every FP32 score, including losing vocabulary entries, and requires evidence that each requested kernel ran. The reported comparisons use the stored GGUF as their starting point.

Core16 and core32 use diagonal Q8_0 panels on P-cores except for eight inputs at widths 1,024 through 2,304. There they pack the inputs. On E-cores they pack inputs in full groups of eight up to 16 or 32 tokens respectively. All other E-core cases keep the original panel. The presets require a hybrid processor with CPUID leaf 1A. Wide diagonal products use 96-block segments. Long packs diagonal Q8_0 panels for batches of at least 256 tokens, with 96-block segments for wide matrices. The control uses the standard ordered panel.

Regrouped prompt sums and vocabulary screening are disabled.

| Model | Prefix | Layout | Scores | Changed rows | Changed top IDs |
|---|---:|---|---:|---:|---:|
| qwen4 | 32 | cpu-op-long | 15,892,480 | 0 | 0 |
| qwen4 | 32 | cpu-op-core16 | 15,892,480 | 0 | 0 |
| qwen4 | 32 | cpu-op-core32 | 15,892,480 | 0 | 0 |
| qwen4 | 2041 | cpu-op-long | 15,892,480 | 0 | 0 |
| qwen4 | 2041 | cpu-op-core16 | 15,892,480 | 0 | 0 |
| qwen4 | 2041 | cpu-op-core32 | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-op-long | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-op-core16 | 15,892,480 | 0 | 0 |
| qwen4 | 509 | cpu-op-core32 | 15,892,480 | 0 | 0 |

All 143,032,320 paired scores matched bit for bit. Layouts at a given prefix reuse the same reference logits. The results cover these prompts, models and CPU build.
