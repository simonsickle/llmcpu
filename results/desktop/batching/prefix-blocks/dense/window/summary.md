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

## qwen2.5-1.5b with eight questions

[Timing report](raw/group156-q2-time.json.gz) · [Log](raw/group156-q2-time.log.gz)

Times are medians from launch. A paired A/B ratio above one favors grouping. The last three columns split pairs by launch order and compare total times.

| Until | A seconds | B seconds | Paired A/B | B wins | A first | B first | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First answer | 6.947 | 6.745 | 1.032× | 3/4 | 0.987× | 1.032× | 0.995× |
| Second answer | 11.816 | 22.666 | 0.517× | 0/4 | 0.541× | 0.517× | 0.526× |
| Last answer | 48.733 | 24.512 | 1.959× | 4/4 | 1.991× | 1.959× | 1.967× |
| Exit | 48.842 | 24.623 | 1.954× | 4/4 | 1.990× | 1.954× | 1.964× |

Process exit ratios in pair order were 2.193×, 1.959×, 1.948×, 1.787×.

## qwen3-4b with eight questions

[Timing report](raw/group156-q3-time.json.gz) · [Log](raw/group156-q3-time.log.gz)

Times are medians from launch. A paired A/B ratio above one favors grouping. The last three columns split pairs by launch order and compare total times.

| Until | A seconds | B seconds | Paired A/B | B wins | A first | B first | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First answer | 19.224 | 18.988 | 1.003× | 3/4 | 0.976× | 1.010× | 0.992× |
| Second answer | 33.876 | 63.028 | 0.546× | 0/4 | 0.526× | 0.553× | 0.539× |
| Last answer | 133.056 | 67.775 | 2.022× | 4/4 | 1.905× | 2.022× | 1.959× |
| Exit | 133.163 | 67.911 | 2.020× | 4/4 | 1.903× | 2.020× | 1.957× |

Process exit ratios in pair order were 2.044×, 2.037×, 2.003×, 1.762×.
