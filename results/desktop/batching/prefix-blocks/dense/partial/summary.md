# Reusing part of a prompt block on dense Qwen models

[Method](README.md) · [Statistics](captures.json) · [Build](link.json) · [Launch manifest](launch.sha256)

A reuses complete 256-token blocks. B can reuse additional groups of 32 tokens. Each queue has three questions, with no cache hit on the first question. Counts cover the entire queue. The FP32 total counts vocabulary scores for one setting.

| Check | Log | Model | Input IDs | Reused A | Reused B | Evaluated A | Evaluated B | Output IDs | FP32 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/partial116-q3-check.json.gz) | [Log](raw/partial116-q3-check.log.gz) | qwen3-4b | 2,225 | 1,024 | 1,344 | 1,201 | 881 | 12 | 1,823,232 |
| [AVX2](raw/partial116-q3-avx2.json.gz) | [Log](raw/partial116-q3-avx2.log.gz) | qwen3-4b | 2,225 | 1,024 | 1,344 | 1,201 | 881 | 12 | 1,823,232 |
| [Automatic](raw/partial116-q2-check.json.gz) | [Log](raw/partial116-q2-check.log.gz) | qwen2.5-1.5b | 2,225 | 1,024 | 1,344 | 1,201 | 881 | 12 | 1,823,232 |
| [AVX2](raw/partial116-q2-avx2.json.gz) | [Log](raw/partial116-q2-avx2.log.gz) | qwen2.5-1.5b | 2,225 | 1,024 | 1,344 | 1,201 | 881 | 12 | 1,823,232 |

Each check compares output IDs and score digests within one CPU setting.
On qwen3-4b, the automatic and AVX2 trajectories matched.
On qwen2.5-1.5b, the automatic and AVX2 trajectories matched.
