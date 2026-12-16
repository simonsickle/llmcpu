# Q4_K prefetch on two mapped Qwen models

[Method](README.md) · [All pairs](captures.json) · [Native checks](native.log) · [Build](build.json)

The baseline and both hints matched their [previous full-vocabulary results](../../summary.md) on each CPU path, including the warm-up. Counts cover one setting. The marker columns count launches using four rows, T0 at two blocks or T1 at six blocks.

| Model | Check | Log | Prompt IDs | Output IDs | FP32 scores | Four rows | T0 at 2 | T1 at 6 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen2.5-1.5b | [AVX-512](raw/ahead198-q2-check.json.gz) | [Log](raw/ahead198-q2-check.log.gz) | 386 | 114 | 17,320,704 | 3/3 | 1/3 | 1/3 |
