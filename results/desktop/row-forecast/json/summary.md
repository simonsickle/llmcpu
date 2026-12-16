# Verified proposals from JSON rows

[Method](README.md) · [Native checks](native.log) · [Build](build.json) · [Statistics](captures.json)

Within each check, both splice settings emitted the same token IDs, text and finish reasons as direct decoding. Strict checks grade the answer separately. The repeated city question counts once here.

Each position has 151,936 FP32 vocabulary scores. A position matches when the entire vector has the same digest as direct decoding. Counts cover committed positions. Other rows in a rejected proposal remain in the diagnostic trace.

| Model | Check | Log | Task | Output IDs | FP32 values per setting | Original matches | JSON matches | Strict |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| qwen2.5-1.5b | [AVX-512](raw/json196-q2-check.json.gz) | [Log](raw/json196-q2-check.log.gz) | City | 2 | 303,872 | 2/2 | 2/2 | Pass |
| qwen2.5-1.5b | [AVX-512](raw/json196-q2-check.json.gz) | [Log](raw/json196-q2-check.log.gz) | CSV | 92 | 13,978,112 | 92/92 | 92/92 | Pass |
| qwen2.5-1.5b | [AVX-512](raw/json196-q2-check.json.gz) | [Log](raw/json196-q2-check.log.gz) | Print statements | 96 | 14,585,856 | 96/96 | 96/96 | Fail |
| qwen2.5-1.5b | [AVX-512](raw/json196-q2-check.json.gz) | [Log](raw/json196-q2-check.log.gz) | Arithmetic | 3 | 455,808 | 3/3 | 3/3 | Pass |
| qwen3-4b | [AVX-512](raw/json196-q3-check.json.gz) | [Log](raw/json196-q3-check.log.gz) | City | 2 | 303,872 | 2/2 | 2/2 | Pass |
| qwen3-4b | [AVX-512](raw/json196-q3-check.json.gz) | [Log](raw/json196-q3-check.log.gz) | CSV | 92 | 13,978,112 | 92/92 | 92/92 | Pass |
| qwen3-4b | [AVX-512](raw/json196-q3-check.json.gz) | [Log](raw/json196-q3-check.log.gz) | Print statements | 98 | 14,889,728 | 98/98 | 98/98 | Fail |
| qwen3-4b | [AVX-512](raw/json196-q3-check.json.gz) | [Log](raw/json196-q3-check.log.gz) | Arithmetic | 3 | 455,808 | 3/3 | 3/3 | Pass |
| qwen2.5-1.5b | [AVX2](raw/json196-q2-avx2.json.gz) | [Log](raw/json196-q2-avx2.log.gz) | City | 2 | 303,872 | 2/2 | 2/2 | Pass |
| qwen2.5-1.5b | [AVX2](raw/json196-q2-avx2.json.gz) | [Log](raw/json196-q2-avx2.log.gz) | CSV | 92 | 13,978,112 | 92/92 | 92/92 | Pass |
| qwen2.5-1.5b | [AVX2](raw/json196-q2-avx2.json.gz) | [Log](raw/json196-q2-avx2.log.gz) | Print statements | 96 | 14,585,856 | 96/96 | 96/96 | Fail |
| qwen2.5-1.5b | [AVX2](raw/json196-q2-avx2.json.gz) | [Log](raw/json196-q2-avx2.log.gz) | Arithmetic | 3 | 455,808 | 3/3 | 3/3 | Pass |
| qwen3-4b | [AVX2](raw/json196-q3-avx2.json.gz) | [Log](raw/json196-q3-avx2.log.gz) | City | 2 | 303,872 | 2/2 | 2/2 | Pass |
| qwen3-4b | [AVX2](raw/json196-q3-avx2.json.gz) | [Log](raw/json196-q3-avx2.log.gz) | CSV | 92 | 13,978,112 | 92/92 | 92/92 | Pass |
| qwen3-4b | [AVX2](raw/json196-q3-avx2.json.gz) | [Log](raw/json196-q3-avx2.log.gz) | Print statements | 98 | 14,889,728 | 98/98 | 98/98 | Fail |
| qwen3-4b | [AVX2](raw/json196-q3-avx2.json.gz) | [Log](raw/json196-q3-avx2.log.gz) | Arithmetic | 3 | 455,808 | 3/3 | 3/3 | Pass |

## Proposal use

Counts show accepted versus offered tokens across all proposal sources. The last three columns count row probes, forecasts and maximum verification batch size for JSON splice. Each verification batch includes an extra target position.

| Model | Check | Task | Original splice | JSON splice | Probes | Forecasts | Largest batch |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| qwen2.5-1.5b | AVX-512 | CSV | 0/0 | 78/78 | 1 | 1 | 42 |
| qwen2.5-1.5b | AVX-512 | Print statements | 0/0 | 70/77 | 0 | 1 | 47 |
| qwen3-4b | AVX-512 | CSV | 0/0 | 78/78 | 1 | 1 | 42 |
| qwen3-4b | AVX-512 | Print statements | 0/0 | 77/77 | 0 | 1 | 47 |
| qwen2.5-1.5b | AVX2 | CSV | 0/0 | 78/78 | 1 | 1 | 42 |
| qwen2.5-1.5b | AVX2 | Print statements | 0/0 | 70/77 | 0 | 1 | 47 |
| qwen3-4b | AVX2 | CSV | 0/0 | 78/78 | 1 | 1 | 42 |
| qwen3-4b | AVX2 | Print statements | 0/0 | 77/77 | 0 | 1 | 47 |

## qwen2.5-1.5b on a running server

[Requests](raw/json196-q2-time.json.gz) · [Log](raw/json196-q2-time.log.gz)

Medians across six trials include prompt processing. The answer clock stops at the first visible text. The last column shows the median of each request’s longest gap between output chunks.

| Task | Setting | First text, s | Complete request, s | Longest gap, ms |
| --- | --- | ---: | ---: | ---: |
| CSV | Direct | 1.050 | 3.841 | 72.6 |
| CSV | Original splice | 1.010 | 3.728 | 53.0 |
| CSV | JSON splice | 0.988 | 2.253 | 428.5 |
| Print statements | Direct | 1.024 | 3.941 | 55.1 |
| Print statements | Original splice | 0.969 | 3.911 | 78.0 |
| Print statements | JSON splice | 1.018 | 2.600 | 488.1 |

Ratios divide the baseline request time by JSON splice time. Values above one favor JSON splice. Order columns split the paired medians by launch order. Overall divides the sums of all six requests.

| Task | Baseline | Paired ratio | JSON wins | Baseline first | JSON first | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CSV | Direct | 1.788× | 6/6 | 1.652× | 1.827× | 1.760× |
| CSV | Original splice | 1.610× | 6/6 | 1.660× | 1.546× | 1.697× |
| Print statements | Direct | 1.550× | 6/6 | 1.455× | 1.645× | 1.498× |
| Print statements | Original splice | 1.545× | 6/6 | 1.571× | 1.342× | 1.466× |

## qwen3-4b on a running server

[Requests](raw/json196-q3-time.json.gz) · [Log](raw/json196-q3-time.log.gz)

Medians across six trials include prompt processing. The answer clock stops at the first visible text. The last column shows the median of each request’s longest gap between output chunks.

| Task | Setting | First text, s | Complete request, s | Longest gap, ms |
| --- | --- | ---: | ---: | ---: |
| CSV | Direct | 2.315 | 8.233 | 99.4 |
| CSV | Original splice | 2.347 | 8.222 | 108.3 |
| CSV | JSON splice | 2.318 | 5.315 | 1175.8 |
| Print statements | Direct | 2.474 | 9.250 | 131.5 |
| Print statements | Original splice | 2.479 | 8.929 | 94.9 |
| Print statements | JSON splice | 2.446 | 5.821 | 1333.1 |

Ratios divide the baseline request time by JSON splice time. Values above one favor JSON splice. Order columns split the paired medians by launch order. Overall divides the sums of all six requests.

| Task | Baseline | Paired ratio | JSON wins | Baseline first | JSON first | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CSV | Direct | 1.520× | 6/6 | 1.678× | 1.454× | 1.584× |
| CSV | Original splice | 1.620× | 6/6 | 1.640× | 1.467× | 1.583× |
| Print statements | Direct | 1.598× | 6/6 | 1.608× | 1.443× | 1.523× |
| Print statements | Original splice | 1.491× | 6/6 | 1.471× | 1.642× | 1.449× |
