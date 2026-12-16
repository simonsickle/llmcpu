# Sequential questions across several documents

[Method](README.md) · [Build](build.json) · [Native checks](native.log) · [Answers and statistics](captures.json)

A keeps the previous prompt. B keeps four prompt histories. Both answer each question before the producer sends the next timed request. Both use three CPU workers.

Each check matched the prompt IDs, answer text, generated IDs and vocabulary score digests between A and B. The first queue has eight questions. The second fills four slots and then replaces older entries. Counts cover one setting. Reuse counts prompt tokens. Memory shows the largest server high-water mark sampled after an answer, in MiB.

| Model | Check | Log | Questions | Prompts | Output IDs | FP32 scores | A reuse | B reuse | A MiB | B MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Granite | [AVX-512](raw/holds175-granite-check.json.gz) | [Log](raw/holds175-granite-check.log.gz) | 8 | 9,654 | 96 | 4,718,880 | 768 | 5,120 | 935.4 | 1,016.7 |
| Granite | [AVX-512](raw/holds175-granite-check.json.gz) | [Log](raw/holds175-granite-check.log.gz) | 7 | 3,146 | 59 | 2,900,145 | 0 | 256 | 933.7 | 928.3 |
| Granite | [AVX2](raw/holds175-granite-avx2.json.gz) | [Log](raw/holds175-granite-avx2.log.gz) | 8 | 9,654 | 96 | 4,718,880 | 768 | 5,120 | 935.1 | 1,016.8 |
| Granite | [AVX2](raw/holds175-granite-avx2.json.gz) | [Log](raw/holds175-granite-avx2.log.gz) | 7 | 3,146 | 59 | 2,900,145 | 0 | 256 | 934.4 | 928.4 |
| Qwen3 0.6B | [AVX-512](raw/holds175-q3-check.json.gz) | [Log](raw/holds175-q3-check.log.gz) | 8 | 8,796 | 34 | 5,165,824 | 768 | 5,120 | 909.7 | 1,052.8 |
| Qwen3 0.6B | [AVX-512](raw/holds175-q3-check.json.gz) | [Log](raw/holds175-q3-check.log.gz) | 7 | 2,825 | 27 | 4,102,272 | 0 | 256 | 908.5 | 866.5 |
| Qwen3 0.6B | [AVX2](raw/holds175-q3-avx2.json.gz) | [Log](raw/holds175-q3-avx2.log.gz) | 8 | 8,796 | 34 | 5,165,824 | 768 | 5,120 | 910.4 | 1,052.3 |
| Qwen3 0.6B | [AVX2](raw/holds175-q3-avx2.json.gz) | [Log](raw/holds175-q3-avx2.log.gz) | 7 | 2,825 | 27 | 4,102,272 | 0 | 256 | 908.8 | 866.7 |

## Granite with eight questions

[Command clocks](raw/holds175-granite-time.json.gz) · [Log](raw/holds175-granite-time.log.gz)

Times start at launch except for the interval from the first reply to the last. Reply clocks mark complete output lines. Times are medians in milliseconds. The paired ratio is the median of the four A/B ratios. Above one favors B. AB and BA split the pairs by launch order. Overall divides summed times.

| Interval | A ms | B ms | Paired ratio | B wins | AB | BA | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First reply | 4,507.11 | 4,148.36 | 1.0958× | 3/4 | 1.0608× | 1.0960× | 1.0701× |
| Second reply | 8,159.43 | 8,440.04 | 0.9793× | 2/4 | 0.9199× | 0.9856× | 0.9470× |
| Last reply | 32,148.35 | 19,185.62 | 1.6864× | 4/4 | 1.6758× | 1.6996× | 1.6874× |
| Through exit | 32,240.02 | 19,300.96 | 1.6786× | 4/4 | 1.6706× | 1.6917× | 1.6808× |
| First to last reply | 27,618.32 | 14,872.04 | 1.8723× | 4/4 | 1.8594× | 1.8723× | 1.8632× |

## Qwen3 0.6B with eight questions

[Command clocks](raw/holds175-q3-time.json.gz) · [Log](raw/holds175-q3-time.log.gz)

Times start at launch except for the interval from the first reply to the last. Reply clocks mark complete output lines. Times are medians in milliseconds. The paired ratio is the median of the four A/B ratios. Above one favors B. AB and BA split the pairs by launch order. Overall divides summed times.

| Interval | A ms | B ms | Paired ratio | B wins | AB | BA | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First reply | 6,132.16 | 6,236.32 | 0.9597× | 2/4 | 0.9597× | 0.9852× | 0.9673× |
| Second reply | 10,444.65 | 12,209.60 | 0.8797× | 1/4 | 0.8650× | 0.9201× | 0.8901× |
| Last reply | 40,590.27 | 21,473.56 | 1.9054× | 4/4 | 1.8751× | 2.0152× | 1.9429× |
| Through exit | 40,754.44 | 21,640.08 | 1.8984× | 4/4 | 1.8683× | 2.0073× | 1.9356× |
| First to last reply | 34,820.99 | 15,237.24 | 2.3044× | 4/4 | 2.2613× | 2.4364× | 2.3489× |
