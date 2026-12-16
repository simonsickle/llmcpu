# Streaming JSON lists with a 31-token forecast

[Method](README.md) · [All statistics](captures.json) · [Source and executable hashes](launch.sha256)

The original setting allows 15 draft tokens. Early 15 adds the first list guess. Early 31 and Early 63 can also propose more tokens after the list format matches.

Each score check compares all committed scores, token IDs, text and stopping conditions with direct decoding. Strict checks include one string per line. A failed grade can match direct decoding. The plain question runs twice and is counted once. The widest verification batch includes the anchor.

## qwen3-0.6b · proof

[Report](raw/stream118-q3-proof.json.gz) · [Log](raw/stream118-q3-proof.log.gz)

Tasks included in the timing total — list, labels

| Task | Correct values | Strict | Output IDs | FP32 per setting | Early 31 accepted / offered | Widest batch |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| clipped | False | False | 27 | 4,102,272 | 22 / 22 | 13 |
| labels | True | True | 149 | 22,638,464 | 139 / 139 | 32 |
| list | True | True | 121 | 18,384,256 | 112 / 112 | 32 |
| object | True | True | 24 | 3,646,464 | 13 / 21 | 8 |
| plain | True | True | 2 | 303,872 | 0 / 0 | 0 |
| reverse | False | False | 41 | 6,229,376 | 14 / 30 | 13 |

## qwen3-0.6b · avx2

[Report](raw/stream118-q3-avx2.json.gz) · [Log](raw/stream118-q3-avx2.log.gz)

| Task | Correct values | Strict | Output IDs | FP32 per setting | Early 31 accepted / offered | Widest batch |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| clipped | False | False | 27 | 4,102,272 | 22 / 22 | 13 |
| list | True | True | 121 | 18,384,256 | 112 / 112 | 32 |
| plain | True | True | 2 | 303,872 | 0 / 0 | 0 |
| reverse | False | False | 41 | 6,229,376 | 14 / 30 | 13 |

## qwen2.5-1.5b · proof

[Report](raw/stream118-q2-proof.json.gz) · [Log](raw/stream118-q2-proof.log.gz)

Tasks included in the timing total — list, labels

| Task | Correct values | Strict | Output IDs | FP32 per setting | Early 31 accepted / offered | Widest batch |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| clipped | False | False | 27 | 4,102,272 | 20 / 22 | 13 |
| labels | True | True | 153 | 23,246,208 | 140 / 145 | 32 |
| list | True | True | 125 | 18,992,000 | 113 / 118 | 32 |
| object | True | True | 24 | 3,646,464 | 13 / 21 | 8 |
| plain | True | True | 2 | 303,872 | 0 / 0 | 0 |
| reverse | False | False | 36 | 5,469,696 | 2 / 18 | 3 |

## qwen2.5-1.5b · avx2

[Report](raw/stream118-q2-avx2.json.gz) · [Log](raw/stream118-q2-avx2.log.gz)

| Task | Correct values | Strict | Output IDs | FP32 per setting | Early 31 accepted / offered | Widest batch |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| clipped | False | False | 27 | 4,102,272 | 20 / 22 | 13 |
| list | True | True | 125 | 18,992,000 | 113 / 118 | 32 |
| plain | True | True | 2 | 303,872 | 0 / 0 | 0 |
| reverse | False | False | 36 | 5,469,696 | 2 / 18 | 3 |
