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

## Fresh launches

[Original timings](raw/pages167-time.json.gz) · [Log](raw/pages167-time.log.gz)

Each row compares medians across fresh commands. Elapsed times to the first answer byte and to exit start before Python launches. Loading ends at server readiness. All times are in milliseconds. CPU time sums the threads’ work. Minor faults count events. Ratios divide A by B, so values above one favor B. AB and BA separate paired medians by launch order. Overall divides the two sums.

| Prompt and context | Measure | A | B | Paired ratio | B wins | AB | BA | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short, 4,096 | First byte | 847.46 | 425.73 | 1.9644× | 10/12 | 2.3241× | 1.7005× | 1.8105× |
| Short, 4,096 | Process exit | 1,033.93 | 542.24 | 1.5983× | 10/12 | 2.2869× | 1.4968× | 1.6769× |
| Short, 4,096 | Loading | 520.00 | 180.00 | 2.7000× | 12/12 | 3.4750× | 2.7000× | 3.6063× |
| Short, 4,096 | CPU time | 1,691.67 | 1,003.45 | 1.4173× | 10/12 | 2.0928× | 1.3486× | 1.3724× |
| Short, 4,096 | Minor faults | 148,274.50 | 34,365.50 | 4.3149× | 12/12 | 4.3131× | 4.3161× | 4.3152× |
| Short, 8,192 | First byte | 1,819.20 | 473.85 | 3.4898× | 12/12 | 4.3601× | 3.0988× | 3.1993× |
| Short, 8,192 | Process exit | 2,078.21 | 599.39 | 3.1330× | 12/12 | 3.6031× | 2.8602× | 3.1646× |
| Short, 8,192 | Loading | 1,500.00 | 205.00 | 7.3155× | 12/12 | 9.3750× | 6.5655× | 6.1828× |
| Short, 8,192 | CPU time | 3,080.89 | 1,074.97 | 2.6641× | 12/12 | 2.9344× | 2.6359× | 2.6584× |
| Short, 8,192 | Minor faults | 263,006.50 | 34,383.50 | 7.6490× | 12/12 | 7.6488× | 7.6490× | 7.6486× |
| Article, 4,096 | First byte | 14,350.21 | 14,604.20 | 0.9861× | 2/4 | 0.9937× | 0.9861× | 0.9900× |
| Article, 4,096 | Process exit | 15,464.98 | 15,671.40 | 0.9805× | 2/4 | 1.0089× | 0.9805× | 0.9940× |
| Article, 4,096 | Loading | 465.00 | 160.00 | 2.5000× | 4/4 | 2.5000× | 2.7562× | 2.3053× |
| Article, 4,096 | CPU time | 44,669.22 | 45,911.09 | 0.9677× | 1/4 | 0.9999× | 0.9628× | 0.9807× |
| Article, 4,096 | Minor faults | 156,962.00 | 121,439.50 | 1.2893× | 4/4 | 1.2925× | 1.2893× | 1.2909× |

Short questions touch a small fraction of the KV allocation. Longer requests can move page faults into prompt processing. These checks do not measure the resident memory of a full context or the speed of every prompt.
