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
