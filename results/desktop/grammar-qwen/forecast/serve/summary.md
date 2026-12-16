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

## qwen3-0.6b · time

[Report](raw/schema108-q3-time.json.gz) · [Log](raw/schema108-q3-time.log.gz)

A is the existing schema setting. Each B is compared with A in all four rounds. Ratios are medians of A time divided by B time. Values below one favor A. Only eligible tasks enter the total.

| Task | Eligible | B | A ms | B ms | Paired | B wins | A first | B first | Total time ratio |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| list | True | seed | 1347.54 | 1240.59 | 1.082× | 4/4 | 1.062× | 1.211× | 1.136× |
| list | True | wide | 1347.54 | 1328.66 | 1.016× | 2/4 | 0.937× | 1.299× | 1.094× |
| list | True | both | 1347.54 | 1095.08 | 1.202× | 4/4 | 1.378× | 1.202× | 1.266× |
| labels | True | seed | 1620.29 | 1502.89 | 1.078× | 3/4 | 1.078× | 1.148× | 1.107× |
| labels | True | wide | 1620.29 | 1407.64 | 1.207× | 4/4 | 1.208× | 1.149× | 1.176× |
| labels | True | both | 1620.29 | 1255.19 | 1.303× | 4/4 | 1.348× | 1.303× | 1.323× |
| total | True | seed | 3046.67 | 2712.95 | 1.106× | 4/4 | 1.071× | 1.171× | 1.120× |
| total | True | wide | 3046.67 | 2691.28 | 1.132× | 4/4 | 1.071× | 1.207× | 1.137× |
| total | True | both | 3046.67 | 2399.06 | 1.256× | 4/4 | 1.357× | 1.256× | 1.296× |

| Task | Setting | Median first visible ms | Median longest gap ms | Worst gap ms |
| --- | --- | ---: | ---: | ---: |
| list | both | 371.22 | 323.20 | 418.49 |
| list | schema | 339.12 | 121.70 | 166.36 |
| list | seed | 350.85 | 124.94 | 188.34 |
| list | wide | 395.95 | 381.32 | 441.64 |
| labels | both | 377.75 | 320.05 | 374.11 |
| labels | schema | 378.38 | 155.98 | 283.54 |
| labels | seed | 379.69 | 145.96 | 243.05 |
| labels | wide | 397.44 | 347.60 | 394.22 |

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
