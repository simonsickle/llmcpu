# Shared documents with 4,096 positions on dense Qwen models

[Method](README.md) · [Statistics](captures.json) · [Build](link.json) · [Launch manifest](launch.sha256)

Three questions use one mapped slot and three CPU workers. The first prompt has no cache hit. The comparison checks every vocabulary score for the four generated tokens of each question.

| CPU | Log | Model | Input IDs | Reused IDs | Evaluated with reuse | Output IDs | FP32 per setting | Tuned operations |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| [Automatic](raw/long120-q3-check.json.gz) | [Log](raw/long120-q3-check.log.gz) | qwen3-4b | 6,449 | 4,096 | 2,353 | 12 | 1,823,232 | products, transpose, masks, paired, prefetch, four |
| [AVX2](raw/long120-q3-avx2.json.gz) | [Log](raw/long120-q3-avx2.log.gz) | qwen3-4b | 6,449 | 4,096 | 2,353 | 12 | 1,823,232 | — |
| [Automatic](raw/long120-q2-check.json.gz) | [Log](raw/long120-q2-check.log.gz) | qwen2.5-1.5b | 6,449 | 4,096 | 2,353 | 12 | 1,823,232 | — |
| [AVX2](raw/long120-q2-avx2.json.gz) | [Log](raw/long120-q2-avx2.log.gz) | qwen2.5-1.5b | 6,449 | 4,096 | 2,353 | 12 | 1,823,232 | — |

Each score check compares fresh requests, recomputation and complete-block reuse within the same CPU setting. Qwen3 also checks tuned attention with reuse.
On qwen3-4b, automatic and AVX2 trajectories matched.
On qwen2.5-1.5b, automatic and AVX2 trajectories matched.
