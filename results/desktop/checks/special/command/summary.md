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
