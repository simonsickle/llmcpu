# Q4_K prefetch on two mapped Qwen models

[Method](README.md) · [All pairs](captures.json) · [Native checks](native.log) · [Build](build.json)

The baseline and both hints matched their [previous full-vocabulary results](../../summary.md) on each CPU path, including the warm-up. Counts cover one setting. The marker columns count launches using four rows, T0 at two blocks or T1 at six blocks.

| Model | Check | Log | Prompt IDs | Output IDs | FP32 scores | Four rows | T0 at 2 | T1 at 6 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen2.5-1.5b | [AVX-512](raw/ahead198-q2-check.json.gz) | [Log](raw/ahead198-q2-check.log.gz) | 386 | 114 | 17,320,704 | 3/3 | 1/3 | 1/3 |
| qwen2.5-1.5b | [AVX2](raw/ahead198-q2-avx2.json.gz) | [Log](raw/ahead198-q2-avx2.log.gz) | 91 | 50 | 7,596,800 | 0/3 | 0/3 | 0/3 |
| qwen3-4b | [AVX-512](raw/ahead198-q3-check.json.gz) | [Log](raw/ahead198-q3-check.log.gz) | 323 | 114 | 17,320,704 | 3/3 | 1/3 | 1/3 |
| qwen3-4b | [AVX2](raw/ahead198-q3-avx2.json.gz) | [Log](raw/ahead198-q3-avx2.log.gz) | 49 | 50 | 7,596,800 | 0/3 | 0/3 | 0/3 |
