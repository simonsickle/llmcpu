# Qwen3 0.6B with demand-zero KV memory

[Method](README.md) · [Native checks](native.log) · [Build](build.json) · [Statistics](captures.json)

A uses the ordinary allocator. B requests private anonymous KV pages on Linux. Both use the same Q8_0 model, three CPU workers and the tuned attention settings.

In each check, A and B matched on token IDs, answer text and every output score. Work counts refer to one setting. The last row for each check includes both turns.

| Check | Log | Prompt and context | Evaluated IDs | Reused IDs | Output IDs | FP32 values |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [AVX-512](raw/pages167-check.json.gz) | [Log](raw/pages167-check.log.gz) | Short, 4,096 | 26 | 0 | 2 | 303,872 |
| [AVX-512](raw/pages167-check.json.gz) | [Log](raw/pages167-check.log.gz) | Short, 8,192 | 26 | 0 | 2 | 303,872 |
| [AVX-512](raw/pages167-check.json.gz) | [Log](raw/pages167-check.log.gz) | Article, 4,096 | 2,815 | 0 | 22 | 3,342,592 |
| [AVX-512](raw/pages167-check.json.gz) | [Log](raw/pages167-check.log.gz) | Two turns, 4,096 | 2,869 | 2,811 | 25 | 3,798,400 |
| [AVX2](raw/pages167-avx2.json.gz) | [Log](raw/pages167-avx2.log.gz) | Short, 4,096 | 26 | 0 | 2 | 303,872 |
| [AVX2](raw/pages167-avx2.json.gz) | [Log](raw/pages167-avx2.log.gz) | Short, 8,192 | 26 | 0 | 2 | 303,872 |
| [AVX2](raw/pages167-avx2.json.gz) | [Log](raw/pages167-avx2.log.gz) | Article, 4,096 | 2,815 | 0 | 22 | 3,342,592 |
| [AVX2](raw/pages167-avx2.json.gz) | [Log](raw/pages167-avx2.log.gz) | Two turns, 4,096 | 2,869 | 2,811 | 25 | 3,798,400 |

## Server memory during the score checks

KV size is the virtual extent mapped by B. Resets count successful page discards. A and B show the server’s resident high-water mark through the last sampled answer. This includes model pages and other allocations. A positive difference favors B.

| Check | Prompt and context | KV MiB | Resets | A MiB | B MiB | A − B MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AVX-512 | Short, 4,096 | 448 | 2 | 1,122.8 | 677.9 | 444.9 |
| AVX-512 | Short, 8,192 | 896 | 2 | 1,570.7 | 677.8 | 892.9 |
| AVX-512 | Article, 4,096 | 448 | 2 | 1,150.3 | 1,012.5 | 137.8 |
| AVX-512 | Two turns, 4,096 | 448 | 3 | 1,150.8 | 1,016.6 | 134.1 |
| AVX2 | Short, 4,096 | 448 | 2 | 1,122.4 | 677.7 | 444.7 |
| AVX2 | Short, 8,192 | 896 | 2 | 1,570.8 | 677.6 | 893.1 |
| AVX2 | Article, 4,096 | 448 | 2 | 1,150.3 | 1,012.5 | 137.8 |
| AVX2 | Two turns, 4,096 | 448 | 3 | 1,151.0 | 1,016.6 | 134.4 |
