# Forecasting fenced JSON lists

The [earlier checks](../../serve/summary.md) and this variant gave identical target decisions and answer grades for every listed score test. All settings that leave the early guess off retained the same proposal counts and widths. The Qwen3 control also checks the early settings.

The early guess uses the six generated opening IDs from Qwen2.5. The table counts accepted guesses from that first attempt alone. A dash indicates no attempt.

| Check | Task | Setting | IDs before guess | Early IDs accepted |
| --- | --- | --- | ---: | ---: |
| q2-proof | list | seed | 6 | 12 |
| q2-proof | list | both | 6 | 12 |
| q2-proof | labels | seed | 6 | 10 |
| q2-proof | labels | both | 6 | 10 |
| q2-avx2 | list | both | 6 | 12 |

Qwen3 starts both forward lists without a fence. Its reverse-order answer starts with a fence. Both early settings proposed 12 extra IDs after the sixth ID. The model rejected all 12, and its incorrect reverse answer stayed unchanged. All other Qwen3 proposals matched the earlier counts and widths.

[Method](README.md) · [Launch files](launch.sha256) · [All statistics](captures.json)

Each score comparison checks delivered IDs, text, stopping conditions and every committed vocabulary vector against direct decoding on the same CPU path. The plain request runs before and after the other cases and is counted once below. The clipped list must hit the 27-token limit.

Values checks the decoded answer. Strict also checks line breaks on arrays. Accepted / offered counts draft IDs in the combined arm after clipping. A rejected suffix stays in the raw trace.

## qwen3-0.6b · proof

[Report](raw/schema111-q3-proof.json.gz) · [Log](raw/schema111-q3-proof.log.gz)

Eligible for the timing total — list, labels

| Task | Values | Strict | Output IDs | FP32 per arm | Accepted / offered | Widest batch | Same as automatic |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| clipped | False | False | 27 | 4,102,272 | 22 / 22 | 13 | — |
| labels | True | True | 149 | 22,638,464 | 141 / 141 | 64 | — |
| list | True | True | 121 | 18,384,256 | 113 / 113 | 64 | — |
| object | True | True | 24 | 3,646,464 | 13 / 21 | 8 | — |
| plain | True | True | 2 | 303,872 | 0 / 0 | 0 | — |
| reverse | False | False | 41 | 6,229,376 | 14 / 30 | 13 | — |

## qwen2.5-1.5b · proof

[Report](raw/schema111-q2-proof.json.gz) · [Log](raw/schema111-q2-proof.log.gz)

Eligible for the timing total — list, labels

| Task | Values | Strict | Output IDs | FP32 per arm | Accepted / offered | Widest batch | Same as automatic |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| clipped | False | False | 27 | 4,102,272 | 20 / 22 | 13 | — |
| labels | True | True | 153 | 23,246,208 | 142 / 147 | 64 | — |
| list | True | True | 125 | 18,992,000 | 114 / 119 | 64 | — |
| object | True | True | 24 | 3,646,464 | 13 / 21 | 8 | — |
| plain | True | True | 2 | 303,872 | 0 / 0 | 0 | — |
| reverse | False | False | 36 | 5,469,696 | 2 / 18 | 3 | — |

## qwen2.5-1.5b · avx2

[Report](raw/schema111-q2-avx2.json.gz) · [Log](raw/schema111-q2-avx2.log.gz)

| Task | Values | Strict | Output IDs | FP32 per arm | Accepted / offered | Widest batch | Same as automatic |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| clipped | False | False | 27 | 4,102,272 | 20 / 22 | 13 | True |
| list | True | True | 125 | 18,992,000 | 114 / 119 | 64 | True |
| plain | True | True | 2 | 303,872 | 0 / 0 | 0 | True |
| reverse | False | False | 36 | 5,469,696 | 2 / 18 | 3 | True |
