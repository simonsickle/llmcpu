# Grouping interleaved document questions on dense Qwen models

[Method](README.md) · [Commands, orders and answers](captures.json) · [Client patch](release.patch.gz) · [Launch manifest](launch.sha256)

A uses the preceding prompt in input order. B groups requests within a window of eight. Both return the same answers in input order. A and B credits count prompt IDs reused. The maximum is calculated independently with the first and last requests fixed for eight rows, or just the first fixed for the four-row final window. Scores count one setting within each CPU path.

| Model | Path | Log | Context | Rows | Prompt IDs | A credit | B credit | Maximum | Output IDs | EOS | FP32 scores |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen2.5-1.5b | [AVX-512](raw/group156-q2-check.json.gz) | [Log](raw/group156-q2-check.log.gz) | 2,048 | 8 | 8,932 | 768 | 5,120 | 5,120 | 35 | 8/8 | 5,317,760 |
| qwen2.5-1.5b | [AVX-512](raw/group156-q2-check.json.gz) | [Log](raw/group156-q2-check.log.gz) | 4,096 | 4 | 4,466 | 0 | 2,048 | 2,048 | 14 | 4/4 | 2,127,104 |
| qwen2.5-1.5b | [AVX2](raw/group156-q2-avx2.json.gz) | [Log](raw/group156-q2-avx2.log.gz) | 2,048 | 8 | 8,932 | 768 | 5,120 | 5,120 | 35 | 8/8 | 5,317,760 |
| qwen2.5-1.5b | [AVX2](raw/group156-q2-avx2.json.gz) | [Log](raw/group156-q2-avx2.log.gz) | 4,096 | 4 | 4,466 | 0 | 2,048 | 2,048 | 14 | 4/4 | 2,127,104 |
| qwen3-4b | [AVX-512](raw/group156-q3-check.json.gz) | [Log](raw/group156-q3-check.log.gz) | 2,048 | 8 | 8,764 | 768 | 5,120 | 5,120 | 26 | 8/8 | 3,950,336 |
| qwen3-4b | [AVX-512](raw/group156-q3-check.json.gz) | [Log](raw/group156-q3-check.log.gz) | 4,096 | 4 | 4,382 | 0 | 2,048 | 2,048 | 12 | 4/4 | 1,823,232 |
| qwen3-4b | [AVX2](raw/group156-q3-avx2.json.gz) | [Log](raw/group156-q3-avx2.log.gz) | 2,048 | 8 | 8,764 | 768 | 5,120 | 5,120 | 26 | 8/8 | 3,950,336 |
| qwen3-4b | [AVX2](raw/group156-q3-avx2.json.gz) | [Log](raw/group156-q3-avx2.log.gz) | 4,096 | 4 | 4,382 | 0 | 2,048 | 2,048 | 12 | 4/4 | 1,823,232 |

The check compares output IDs, scores, answer text and stop reasons. Answer quality has no independent grade. EOS counts natural stops.
