# Short Qwen chat with a special-token index

[Method](README.md) · [Statistics](captures.json) · [Server](link.json) · [Vocabulary study](../summary.md)

Each check matched the original city answer, including the two generated IDs, natural stop and full vocabulary scores. Counts are per setting. Only the diagnostic runs record token IDs and scores.

| Model | CPU path | Prompt IDs | Output IDs | Answer | FP32 values | Transcript |
| --- | --- | ---: | ---: | --- | ---: | --- |
| qwen3-0.6b | [AVX-512](raw/start200-small-check.json.gz) | 26 | 2 | Paris | 303,872 | [Log](raw/start200-small-check.log.gz) |
| qwen3-0.6b | [AVX2](raw/start200-small-avx2.json.gz) | 26 | 2 | Paris | 303,872 | [Log](raw/start200-small-avx2.log.gz) |
| qwen2.5-1.5b | [AVX-512](raw/start200-q2-check.json.gz) | 43 | 2 | Paris | 303,872 | [Log](raw/start200-q2-check.log.gz) |
| qwen2.5-1.5b | [AVX2](raw/start200-q2-avx2.json.gz) | 43 | 2 | Paris | 303,872 | [Log](raw/start200-q2-avx2.log.gz) |
| qwen3-4b | [AVX-512](raw/start200-q3-check.json.gz) | 22 | 2 | Paris | 303,872 | [Log](raw/start200-q3-check.log.gz) |
| qwen3-4b | [AVX2](raw/start200-q3-avx2.json.gz) | 22 | 2 | Paris | 303,872 | [Log](raw/start200-q3-avx2.log.gz) |

## Fresh commands on three Linux workers

A disables the index and B enables it. Both clocks start before launching Python. A and B are medians. Paired A/B is the median ratio within eight pairs. Above one favors B. AB and BA separate the two launch orders. Overall divides the sums. Every command printed the checked answer.

| Model | Interval | A ms | B ms | Paired A/B | B wins | AB | BA | Overall | Transcript |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [qwen3-0.6b](raw/start200-small-time.json.gz) | First byte | 351.20 | 309.04 | 1.120× | 7/8 | 1.141× | 1.120× | 1.110× | [Log](raw/start200-small-time.log.gz) |
| [qwen3-0.6b](raw/start200-small-time.json.gz) | Exit | 437.36 | 399.45 | 1.089× | 6/8 | 1.071× | 1.089× | 1.072× | [Log](raw/start200-small-time.log.gz) |
| [qwen2.5-1.5b](raw/start200-q2-time.json.gz) | First byte | 465.90 | 465.89 | 1.021× | 5/8 | 0.962× | 1.034× | 1.026× | [Log](raw/start200-q2-time.log.gz) |
| [qwen2.5-1.5b](raw/start200-q2-time.json.gz) | Exit | 582.73 | 580.96 | 1.023× | 5/8 | 0.969× | 1.045× | 1.023× | [Log](raw/start200-q2-time.log.gz) |
| [qwen3-4b](raw/start200-q3-time.json.gz) | First byte | 762.55 | 753.34 | 1.009× | 4/8 | 1.045× | 0.978× | 1.016× | [Log](raw/start200-q3-time.log.gz) |
| [qwen3-4b](raw/start200-q3-time.json.gz) | Exit | 967.02 | 940.67 | 1.018× | 5/8 | 1.057× | 0.986× | 1.021× | [Log](raw/start200-q3-time.log.gz) |
