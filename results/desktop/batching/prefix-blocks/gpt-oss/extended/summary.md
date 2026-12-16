# GPT-OSS 20B chat after a longer rewind

[Method](README.md) · [Build](build.json) · [Statistics](captures.json) · [Native checks](native.log)

Both commands reuse complete prompt blocks. A limits rewinds to 256 cells. B allows up to 384 when the retained prefix ends on a 512-cell boundary. Each check compares final answers, generated IDs and vocabulary scores within one CPU path.

| Check | Log | Evaluated A | Evaluated B | Reused B | Rewind distances | Generated IDs | FP32 per setting |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/ring195-check.json.gz) | [Log](raw/ring195-check.log.gz) | 2,386 | 1,362 | 1,024 | 272, 272 | 72 | 14,478,336 |
| [AVX2](raw/ring195-avx2.json.gz) | [Log](raw/ring195-avx2.log.gz) | 2,386 | 1,362 | 1,024 | 272, 272 | 72 | 14,478,336 |

Both settings returned 4, 2, 5 and 7 in order. A reused no tokens. B reused 512 tokens on each of the last two questions.

Across CPU paths, generated IDs and text matched for 4/4 questions. Full sequences of vocabulary score hashes matched for 4/4.
