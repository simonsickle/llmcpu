# GPT-OSS 20B chat after a longer rewind

[Method](README.md) · [Build](build.json) · [Statistics](captures.json) · [Native checks](native.log)

Both commands reuse complete prompt blocks. A limits rewinds to 256 cells. B allows up to 384 when the retained prefix ends on a 512-cell boundary. Each check compares final answers, generated IDs and vocabulary scores within one CPU path.

| Check | Log | Evaluated A | Evaluated B | Reused B | Rewind distances | Generated IDs | FP32 per setting |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/ring195-check.json.gz) | [Log](raw/ring195-check.log.gz) | 2,386 | 1,362 | 1,024 | 272, 272 | 72 | 14,478,336 |
| [AVX2](raw/ring195-avx2.json.gz) | [Log](raw/ring195-avx2.log.gz) | 2,386 | 1,362 | 1,024 | 272, 272 | 72 | 14,478,336 |

Both settings returned 4, 2, 5 and 7 in order. A reused no tokens. B reused 512 tokens on each of the last two questions.

Across CPU paths, generated IDs and text matched for 4/4 questions. Full sequences of vocabulary score hashes matched for 4/4.

## Four paired launches per setting

[Original timings](raw/ring195-time.json.gz) · [Log](raw/ring195-time.log.gz)

Times are medians in seconds. Ratios are medians of A divided by B within each pair. Above one favors B. The last two columns split pairs by launch order. The first answer includes startup. The next two intervals start after the preceding reply. Model file pages can remain in memory between launches. Initial GGUF residency ranged from 9.02 to 9.17 GiB.

| Interval | A s | B s | A/B | B wins | A first | B first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First answer | 13.892 | 17.897 | 0.832× | 2/4 | 0.864× | 0.832× |
| First directory question | 39.092 | 39.512 | 0.937× | 1/4 | 0.917× | 1.059× |
| Two follow-ups | 77.970 | 40.449 | 1.943× | 4/4 | 2.011× | 1.943× |
| All answers from launch | 130.304 | 100.163 | 1.326× | 4/4 | 1.326× | 1.388× |
| Whole command including shutdown | 130.651 | 100.506 | 1.325× | 4/4 | 1.325× | 1.388× |
