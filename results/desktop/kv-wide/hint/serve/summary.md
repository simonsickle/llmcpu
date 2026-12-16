# Qwen3 0.6B paired KV prefetch

[Method](README.md) · [Capture hashes](captures.json) · [Native build](../build.json)

## Score checks

Each arm used the same executable, CPU placement and layout. The checks matched the archived prompt IDs, streamed answers, cache work and every full-vocabulary FP32 digest.

| Check | CPUs | Reference | FP32 values per arm | Cached IDs per arm | Paired markers, plain / wide / hint | Prefetch markers, plain / wide / hint |
| --- | --- | --- | ---: | ---: | --- | --- |
| [2-mapped-check](raw/kvhint87-2-mapped-check.json.gz) | 0, 2 | spread/2-mapped-check | 19,447,808 | 7,424 | 0 / 1 / 1 | 0 / 0 / 1 |
| [3-mapped-avx2-check](raw/kvhint87-3-mapped-avx2-check.json.gz) | 0, 2, 4 | server/check-mapped-avx2 | 19,447,808 | 7,424 | 0 / 0 / 0 | 0 / 0 / 0 |
| [3-mapped-check](raw/kvhint87-3-mapped-check.json.gz) | 0, 2, 4 | server/check-mapped | 19,447,808 | 7,424 | 0 / 1 / 1 | 0 / 0 / 1 |
| [4-mapped-check](raw/kvhint87-4-mapped-check.json.gz) | 0, 2, 3, 4 | spread/4-mapped-check | 19,447,808 | 7,424 | 0 / 1 / 1 | 0 / 0 / 1 |

## Warm decode

Each interval spans 15 decode steps between the first and sixteenth streamed IDs. Each pair divides paired AVX-512 time by paired time with prefetch. Ratios above one favor prefetch. Each order split uses four pairs.

| Timing | IDs | Wide ms | Hint ms | Median ratio | Wins | Wide first | Hint first | Combined | Server ratio | Whole request ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [2-mapped-time](raw/kvhint87-2-mapped-time.json.gz) | 2,049 | 760.81 | 716.72 | 1.0843× | 8/8 | 1.0660× | 1.0843× | 1.0934× | 1.0826× | 1.0829× |
| [2-mapped-time](raw/kvhint87-2-mapped-time.json.gz) | 3,585 | 1071.75 | 959.48 | 1.1497× | 8/8 | 1.1720× | 1.1007× | 1.1315× | 1.1497× | 1.1381× |
| [3-mapped-time](raw/kvhint87-3-mapped-time.json.gz) | 2,049 | 513.16 | 423.10 | 1.2006× | 8/8 | 1.2549× | 1.1653× | 1.1970× | 1.2006× | 1.2056× |
| [3-mapped-time](raw/kvhint87-3-mapped-time.json.gz) | 3,585 | 646.38 | 575.61 | 1.1335× | 7/8 | 1.1253× | 1.1335× | 1.1327× | 1.1360× | 1.1503× |

Milliseconds are within-arm medians. Combined divides total wide time by total hint time. The compressed transcripts include every ratio, first-token latency and prompt processing time.
