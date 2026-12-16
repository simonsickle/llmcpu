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
| qwen3-0.6b | 3 | [AVX2](raw/quick174-small-avx2.json.gz) | [Log](raw/quick174-small-avx2.log.gz) | City, 4,096 | 26 | 2 | stop | 303,872 | 448 | 1,122.8 | 677.8 | 445.0 |
| qwen3-0.6b | 3 | [AVX2](raw/quick174-small-avx2.json.gz) | [Log](raw/quick174-small-avx2.log.gz) | City, 8,192 | 26 | 2 | stop | 303,872 | 896 | 1,571.0 | 678.0 | 893.0 |
| qwen3-0.6b | 3 | [AVX2](raw/quick174-small-avx2.json.gz) | [Log](raw/quick174-small-avx2.log.gz) | CPU cache, 4,096 | 37 | 101 | stop | 15,345,536 | 448 | 1,123.4 | 690.4 | 432.9 |
| qwen3-0.6b | 4 | [AVX-512](raw/quick174-four-check.json.gz) | [Log](raw/quick174-four-check.log.gz) | City, 4,096 | 26 | 2 | stop | 303,872 | 448 | 1,123.0 | 677.7 | 445.3 |
| qwen3-0.6b | 4 | [AVX-512](raw/quick174-four-check.json.gz) | [Log](raw/quick174-four-check.log.gz) | City, 8,192 | 26 | 2 | stop | 303,872 | 896 | 1,570.8 | 678.2 | 892.7 |
| qwen3-0.6b | 4 | [AVX-512](raw/quick174-four-check.json.gz) | [Log](raw/quick174-four-check.log.gz) | CPU cache, 4,096 | 37 | 101 | stop | 15,345,536 | 448 | 1,123.6 | 690.8 | 432.7 |
| qwen3-0.6b | 4 | [AVX2](raw/quick174-four-avx2.json.gz) | [Log](raw/quick174-four-avx2.log.gz) | City, 4,096 | 26 | 2 | stop | 303,872 | 448 | 1,123.2 | 677.9 | 445.3 |
| qwen3-0.6b | 4 | [AVX2](raw/quick174-four-avx2.json.gz) | [Log](raw/quick174-four-avx2.log.gz) | City, 8,192 | 26 | 2 | stop | 303,872 | 896 | 1,571.2 | 678.4 | 892.7 |
| qwen3-0.6b | 4 | [AVX2](raw/quick174-four-avx2.json.gz) | [Log](raw/quick174-four-avx2.log.gz) | CPU cache, 4,096 | 37 | 101 | stop | 15,345,536 | 448 | 1,123.6 | 691.0 | 432.6 |
| qwen2.5-1.5b | 3 | [AVX-512](raw/quick174-q2-check.json.gz) | [Log](raw/quick174-q2-check.log.gz) | City, 4,096 | 43 | 2 | stop | 303,872 | 112 | 1,122.9 | 1,012.7 | 110.3 |
| qwen2.5-1.5b | 3 | [AVX-512](raw/quick174-q2-check.json.gz) | [Log](raw/quick174-q2-check.log.gz) | City, 8,192 | 43 | 2 | stop | 303,872 | 224 | 1,235.4 | 1,012.8 | 222.6 |
| qwen2.5-1.5b | 3 | [AVX-512](raw/quick174-q2-check.json.gz) | [Log](raw/quick174-q2-check.log.gz) | CPU cache, 4,096 | 54 | 49 | stop | 7,444,864 | 112 | 1,126.7 | 1,017.7 | 109.0 |
| qwen2.5-1.5b | 3 | [AVX2](raw/quick174-q2-avx2.json.gz) | [Log](raw/quick174-q2-avx2.log.gz) | City, 4,096 | 43 | 2 | stop | 303,872 | 112 | 1,123.7 | 1,012.6 | 111.1 |
| qwen2.5-1.5b | 3 | [AVX2](raw/quick174-q2-avx2.json.gz) | [Log](raw/quick174-q2-avx2.log.gz) | City, 8,192 | 43 | 2 | stop | 303,872 | 224 | 1,235.4 | 1,013.2 | 222.2 |
| qwen2.5-1.5b | 3 | [AVX2](raw/quick174-q2-avx2.json.gz) | [Log](raw/quick174-q2-avx2.log.gz) | CPU cache, 4,096 | 54 | 49 | stop | 7,444,864 | 112 | 1,126.6 | 1,017.4 | 109.2 |
| qwen3-4b | 3 | [AVX-512](raw/quick174-q3-check.json.gz) | [Log](raw/quick174-q3-check.log.gz) | City, 4,096 | 22 | 2 | stop | 303,872 | 576 | 3,024.3 | 2,451.6 | 572.7 |
| qwen3-4b | 3 | [AVX-512](raw/quick174-q3-check.json.gz) | [Log](raw/quick174-q3-check.log.gz) | City, 8,192 | 22 | 2 | stop | 303,872 | 1,152 | 3,599.9 | 2,451.5 | 1,148.4 |
| qwen3-4b | 3 | [AVX-512](raw/quick174-q3-check.json.gz) | [Log](raw/quick174-q3-check.log.gz) | CPU cache, 4,096 | 33 | 77 | stop | 11,699,072 | 576 | 3,026.1 | 2,465.7 | 560.4 |
| qwen3-4b | 3 | [AVX2](raw/quick174-q3-avx2.json.gz) | [Log](raw/quick174-q3-avx2.log.gz) | City, 4,096 | 22 | 2 | stop | 303,872 | 576 | 3,024.3 | 2,451.8 | 572.5 |
| qwen3-4b | 3 | [AVX2](raw/quick174-q3-avx2.json.gz) | [Log](raw/quick174-q3-avx2.log.gz) | City, 8,192 | 22 | 2 | stop | 303,872 | 1,152 | 3,600.3 | 2,452.0 | 1,148.4 |
| qwen3-4b | 3 | [AVX2](raw/quick174-q3-avx2.json.gz) | [Log](raw/quick174-q3-avx2.log.gz) | CPU cache, 4,096 | 33 | 77 | stop | 11,699,072 | 576 | 3,026.3 | 2,465.8 | 560.5 |
