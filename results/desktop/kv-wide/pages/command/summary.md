# Short Qwen questions with automatic KV paging on Linux

[Method](README.md) · [Recorded statistics](captures.json) · [Launcher change](release.patch.gz) · [Build manifest](launch.sha256)

A uses `--tuned-ops` with `LLMCPU_KV_PAGES=0`. B uses ordinary chat on Qwen3 0.6B and `--tuned-ops` on both larger models. Each pair uses the same model, worker count, weight layout and operators.

## Answers and peak memory

Within each check both settings matched on output text, generated IDs and vocabulary scores. Token and score counts are for one setting. Peak memory is the server’s Linux resident high-water mark through the answer, including model pages. These are individual samples.

| Model | Workers | Path | Log | Question and context | Input IDs | Output IDs | Stop | FP32 values | KV MiB | A peak MiB | B peak MiB | A − B MiB |
| --- | ---: | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| qwen3-0.6b | 3 | [AVX-512](raw/quick174-small-check.json.gz) | [Log](raw/quick174-small-check.log.gz) | City, 4,096 | 26 | 2 | stop | 303,872 | 448 | 1,122.7 | 677.4 | 445.2 |
| qwen3-0.6b | 3 | [AVX-512](raw/quick174-small-check.json.gz) | [Log](raw/quick174-small-check.log.gz) | City, 8,192 | 26 | 2 | stop | 303,872 | 896 | 1,570.9 | 677.8 | 893.1 |
| qwen3-0.6b | 3 | [AVX-512](raw/quick174-small-check.json.gz) | [Log](raw/quick174-small-check.log.gz) | CPU cache, 4,096 | 37 | 101 | stop | 15,345,536 | 448 | 1,123.3 | 690.3 | 433.0 |
