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

## qwen2.5-1.5b · time

[Report](raw/schema111-q2-time.json.gz) · [Log](raw/schema111-q2-time.log.gz)

A is the existing schema setting. Each B is compared with A in all four rounds. Ratios are medians of A time divided by B time. Values below one favor A. Only eligible tasks enter the total.

| Task | Eligible | B | A ms | B ms | Paired | B wins | A first | B first | Total time ratio |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| list | True | seed | 3339.51 | 2744.76 | 1.239× | 4/4 | 1.260× | 1.148× | 1.197× |
| list | True | wide | 3339.51 | 2940.39 | 1.089× | 2/4 | 1.041× | 1.160× | 1.064× |
| list | True | both | 3339.51 | 2472.57 | 1.362× | 4/4 | 1.429× | 1.208× | 1.307× |
| labels | True | seed | 3395.07 | 3102.92 | 1.195× | 3/4 | 1.203× | 1.069× | 1.129× |
| labels | True | wide | 3395.07 | 3152.48 | 1.108× | 3/4 | 1.184× | 0.947× | 1.057× |
| labels | True | both | 3395.07 | 3078.59 | 1.085× | 2/4 | 1.085× | 1.183× | 1.122× |
| total | True | seed | 6657.15 | 5734.65 | 1.226× | 3/4 | 1.230× | 1.109× | 1.162× |
| total | True | wide | 6657.15 | 6392.96 | 1.095× | 3/4 | 1.100× | 1.046× | 1.061× |
| total | True | both | 6657.15 | 5551.16 | 1.238× | 4/4 | 1.238× | 1.196× | 1.206× |

| Task | Setting | Median first visible ms | Median longest gap ms | Worst gap ms |
| --- | --- | ---: | ---: | ---: |
| list | both | 748.83 | 895.21 | 994.74 |
| list | schema | 933.34 | 528.12 | 605.96 |
| list | seed | 821.31 | 325.63 | 474.66 |
| list | wide | 867.16 | 930.17 | 1292.32 |
| labels | both | 770.89 | 831.86 | 927.20 |
| labels | schema | 772.07 | 432.00 | 540.92 |
| labels | seed | 769.99 | 403.87 | 565.31 |
| labels | wide | 835.99 | 767.22 | 1020.00 |
