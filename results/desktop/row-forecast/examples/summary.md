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
