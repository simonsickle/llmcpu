# Qwen JSON list generation

[Method](README.md) · [Launch files](launch.sha256) · [All statistics](captures.json)

Each score comparison checks delivered IDs, text, stopping conditions and every committed vocabulary vector against direct decoding on the same CPU path. The plain request runs before and after the other cases and is counted once below. The clipped list must hit the 27-token limit.

Values checks the decoded answer. Strict also checks line breaks on arrays. Accepted / offered counts draft IDs in the combined arm after clipping. A rejected suffix stays in the raw trace.

## qwen3-0.6b · proof

[Report](raw/schema108-q3-proof.json.gz) · [Log](raw/schema108-q3-proof.log.gz)

Eligible for the timing total — list, labels

| Task | Values | Strict | Output IDs | FP32 per arm | Accepted / offered | Widest batch | Same as automatic |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| clipped | False | False | 27 | 4,102,272 | 22 / 22 | 13 | — |
| labels | True | True | 149 | 22,638,464 | 141 / 141 | 64 | — |
| list | True | True | 121 | 18,384,256 | 113 / 113 | 64 | — |
| object | True | True | 24 | 3,646,464 | 13 / 21 | 8 | — |
| plain | True | True | 2 | 303,872 | 0 / 0 | 0 | — |
| reverse | False | False | 41 | 6,229,376 | 14 / 18 | 3 | — |

## qwen3-0.6b · avx2

[Report](raw/schema108-q3-avx2.json.gz) · [Log](raw/schema108-q3-avx2.log.gz)

| Task | Values | Strict | Output IDs | FP32 per arm | Accepted / offered | Widest batch | Same as automatic |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| clipped | False | False | 27 | 4,102,272 | 22 / 22 | 13 | True |
| list | True | True | 121 | 18,384,256 | 113 / 113 | 64 | True |
| plain | True | True | 2 | 303,872 | 0 / 0 | 0 | True |
| reverse | False | False | 41 | 6,229,376 | 14 / 18 | 3 | True |

## qwen2.5-1.5b · proof

[Report](raw/schema108-q2-proof.json.gz) · [Log](raw/schema108-q2-proof.log.gz)

Eligible for the timing total — none

| Task | Values | Strict | Output IDs | FP32 per arm | Accepted / offered | Widest batch | Same as automatic |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| clipped | False | False | 27 | 4,102,272 | 15 / 17 | 8 | — |
| labels | True | True | 153 | 23,246,208 | 138 / 143 | 64 | — |
| list | True | True | 125 | 18,992,000 | 109 / 114 | 64 | — |
| object | True | True | 24 | 3,646,464 | 13 / 21 | 8 | — |
| plain | True | True | 2 | 303,872 | 0 / 0 | 0 | — |
| reverse | False | False | 36 | 5,469,696 | 2 / 18 | 3 | — |

## qwen2.5-1.5b · avx2

[Report](raw/schema108-q2-avx2.json.gz) · [Log](raw/schema108-q2-avx2.log.gz)

| Task | Values | Strict | Output IDs | FP32 per arm | Accepted / offered | Widest batch | Same as automatic |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| clipped | False | False | 27 | 4,102,272 | 15 / 17 | 8 | True |
| list | True | True | 125 | 18,992,000 | 109 / 114 | 64 | True |
| plain | True | True | 2 | 303,872 | 0 / 0 | 0 | True |
| reverse | False | False | 36 | 5,469,696 | 2 / 18 | 3 | True |
