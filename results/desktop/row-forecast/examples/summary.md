# Python statements with one example

[Method](README.md) · [Statistics](captures.json) · [Original build](../json/build.json)

Each request shows the first line and asks for all 16 statements. The strict grade checks the exact text and order, allows one final newline and requires a natural stop. See the [earlier trial](../json/summary.md) for the prompt without an example.

Within each check, both splice settings emitted the same token IDs, text and finish reasons as direct decoding. Strict checks grade the answer separately. The repeated city question counts once here.

Each position has 151,936 FP32 vocabulary scores. A position matches when the entire vector has the same digest as direct decoding. Counts cover committed positions. Other rows in a rejected proposal remain in the diagnostic trace.

| Model | Check | Log | Task | Output IDs | FP32 values per setting | Original matches | JSON matches | Strict |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| qwen2.5-1.5b | [AVX-512](raw/examples298-q2-check.json.gz) | [Log](raw/examples298-q2-check.log.gz) | City | 2 | 303,872 | 2/2 | 2/2 | Pass |
| qwen2.5-1.5b | [AVX-512](raw/examples298-q2-check.json.gz) | [Log](raw/examples298-q2-check.log.gz) | Original records | 111 | 16,864,896 | 111/111 | 111/111 | Fail |
| qwen2.5-1.5b | [AVX-512](raw/examples298-q2-check.json.gz) | [Log](raw/examples298-q2-check.log.gz) | New records | 117 | 17,776,512 | 117/117 | 117/117 | Fail |
| qwen2.5-1.5b | [AVX-512](raw/examples298-q2-check.json.gz) | [Log](raw/examples298-q2-check.log.gz) | Arithmetic | 3 | 455,808 | 3/3 | 3/3 | Pass |
| qwen3-4b | [AVX-512](raw/examples298-q3-check.json.gz) | [Log](raw/examples298-q3-check.log.gz) | City | 2 | 303,872 | 2/2 | 2/2 | Pass |
| qwen3-4b | [AVX-512](raw/examples298-q3-check.json.gz) | [Log](raw/examples298-q3-check.log.gz) | Original records | 115 | 17,472,640 | 115/115 | 115/115 | Pass |
| qwen3-4b | [AVX-512](raw/examples298-q3-check.json.gz) | [Log](raw/examples298-q3-check.log.gz) | New records | 113 | 17,168,768 | 113/113 | 113/113 | Pass |
| qwen3-4b | [AVX-512](raw/examples298-q3-check.json.gz) | [Log](raw/examples298-q3-check.log.gz) | Arithmetic | 3 | 455,808 | 3/3 | 3/3 | Pass |
| qwen2.5-1.5b | [AVX2](raw/examples298-q2-avx2.json.gz) | [Log](raw/examples298-q2-avx2.log.gz) | City | 2 | 303,872 | 2/2 | 2/2 | Pass |
| qwen2.5-1.5b | [AVX2](raw/examples298-q2-avx2.json.gz) | [Log](raw/examples298-q2-avx2.log.gz) | Original records | 111 | 16,864,896 | 111/111 | 111/111 | Fail |
| qwen2.5-1.5b | [AVX2](raw/examples298-q2-avx2.json.gz) | [Log](raw/examples298-q2-avx2.log.gz) | New records | 117 | 17,776,512 | 117/117 | 117/117 | Fail |
| qwen2.5-1.5b | [AVX2](raw/examples298-q2-avx2.json.gz) | [Log](raw/examples298-q2-avx2.log.gz) | Arithmetic | 3 | 455,808 | 3/3 | 3/3 | Pass |
| qwen3-4b | [AVX2](raw/examples298-q3-avx2.json.gz) | [Log](raw/examples298-q3-avx2.log.gz) | City | 2 | 303,872 | 2/2 | 2/2 | Pass |
| qwen3-4b | [AVX2](raw/examples298-q3-avx2.json.gz) | [Log](raw/examples298-q3-avx2.log.gz) | Original records | 115 | 17,472,640 | 115/115 | 115/115 | Pass |
| qwen3-4b | [AVX2](raw/examples298-q3-avx2.json.gz) | [Log](raw/examples298-q3-avx2.log.gz) | New records | 113 | 17,168,768 | 113/113 | 113/113 | Pass |
| qwen3-4b | [AVX2](raw/examples298-q3-avx2.json.gz) | [Log](raw/examples298-q3-avx2.log.gz) | Arithmetic | 3 | 455,808 | 3/3 | 3/3 | Pass |

## Proposal use

Counts show accepted versus offered tokens across all proposal sources. The last three columns count row probes, forecasts and maximum verification batch size for JSON splice. Each verification batch includes an extra target position.

| Model | Check | Task | Original splice | JSON splice | Probes | Forecasts | Largest batch |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| qwen2.5-1.5b | AVX-512 | Original records | 0/13 | 82/112 | 1 | 1 | 61 |
| qwen2.5-1.5b | AVX-512 | New records | 0/0 | 93/97 | 1 | 1 | 60 |
| qwen3-4b | AVX-512 | Original records | 0/13 | 94/111 | 1 | 1 | 61 |
| qwen3-4b | AVX-512 | New records | 0/0 | 93/97 | 1 | 1 | 60 |
| qwen2.5-1.5b | AVX2 | Original records | 0/13 | 82/112 | 1 | 1 | 61 |
| qwen2.5-1.5b | AVX2 | New records | 0/0 | 93/97 | 1 | 1 | 60 |
| qwen3-4b | AVX2 | Original records | 0/13 | 94/111 | 1 | 1 | 61 |
| qwen3-4b | AVX2 | New records | 0/0 | 93/97 | 1 | 1 | 60 |

## qwen2.5-1.5b on a running server

[Requests](raw/examples298-q2-time.json.gz) · [Log](raw/examples298-q2-time.log.gz)

Medians across six trials include prompt processing. The answer clock stops at the first visible text. The last column shows the median of each request’s longest gap between output chunks.

| Task | Setting | First text, s | Complete request, s | Longest gap, ms |
| --- | --- | ---: | ---: | ---: |
| Original records | Direct | 1.120 | 4.209 | 55.1 |
| Original records | Original splice | 1.164 | 4.499 | 172.3 |
| Original records | JSON splice | 1.168 | 3.160 | 618.5 |
| New records | Direct | 1.086 | 4.287 | 56.8 |
| New records | Original splice | 1.014 | 4.288 | 58.6 |
| New records | JSON splice | 1.021 | 2.584 | 601.5 |

Ratios divide the baseline request time by JSON splice time. Values above one favor JSON splice. Order columns split the paired medians by launch order. Overall divides the sums of all six requests.

| Task | Baseline | Paired ratio | JSON wins | Baseline first | JSON first | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original records | Direct | 1.317× | 6/6 | 1.374× | 1.270× | 1.320× |
| Original records | Original splice | 1.459× | 6/6 | 1.427× | 1.490× | 1.452× |
| New records | Direct | 1.621× | 6/6 | 1.649× | 1.482× | 1.578× |
| New records | Original splice | 1.640× | 6/6 | 1.612× | 1.767× | 1.641× |

## qwen3-4b on a running server

[Requests](raw/examples298-q3-time.json.gz) · [Log](raw/examples298-q3-time.log.gz)

Medians across six trials include prompt processing. The answer clock stops at the first visible text. The last column shows the median of each request’s longest gap between output chunks.

| Task | Setting | First text, s | Complete request, s | Longest gap, ms |
| --- | --- | ---: | ---: | ---: |
| Original records | Direct | 2.647 | 10.109 | 102.3 |
| Original records | Original splice | 2.581 | 10.131 | 394.7 |
| Original records | JSON splice | 2.564 | 6.853 | 1599.9 |
| New records | Direct | 2.666 | 9.724 | 113.5 |
| New records | Original splice | 2.628 | 9.968 | 156.6 |
| New records | JSON splice | 2.608 | 6.243 | 1516.4 |

Ratios divide the baseline request time by JSON splice time. Values above one favor JSON splice. Order columns split the paired medians by launch order. Overall divides the sums of all six requests.

| Task | Baseline | Paired ratio | JSON wins | Baseline first | JSON first | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original records | Direct | 1.501× | 6/6 | 1.534× | 1.463× | 1.494× |
| Original records | Original splice | 1.479× | 6/6 | 1.476× | 1.481× | 1.506× |
| New records | Direct | 1.512× | 6/6 | 1.680× | 1.432× | 1.571× |
| New records | Original splice | 1.589× | 6/6 | 1.592× | 1.586× | 1.617× |
