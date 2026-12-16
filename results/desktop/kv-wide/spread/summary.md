# Qwen3 0.6B streamed requests by CPU placement

[Method](README.md) · [Raw record hashes](captures.json) · [Native build](build.json)

Both arms use one resident CPU server per placement and the same executable. Only one server runs at a time. The candidate enables paired AVX-512 attention on eligible singleton operations. Baseline and candidate must agree within the same placement, instruction setting and weight layout.

## Output checks

| Record | CPU IDs | FP32 values compared | Cached tokens per arm | First paired position |
| --- | --- | ---: | ---: | ---: |
| [1-mapped-check](raw/kvspread80-1-mapped-check.json.gz) | 0 | 19,447,808 | 7,424 | 2,048 |
| [2-mapped-avx2-check](raw/kvspread80-2-mapped-avx2-check.json.gz) | 0, 2 | 19,447,808 | 7,424 | None |
| [2-mapped-check](raw/kvspread80-2-mapped-check.json.gz) | 0, 2 | 19,447,808 | 7,424 | 2,048 |
| [2-mapped-smoke](raw/kvspread80-2-mapped-smoke.json.gz) | 0, 2 | 4,861,952 | 256 | None |
| [3-mapped-check](raw/kvspread80-3-mapped-check.json.gz) | 0, 2, 4 | 19,447,808 | 7,424 | 2,048 |
| [4-mapped-check](raw/kvspread80-4-mapped-check.json.gz) | 0, 2, 3, 4 | 19,447,808 | 7,424 | 2,048 |

Positions are zero-based. Full checks use six prompts and two cache replays. Smoke checks use a short prompt and one cache replay. All count one comparison per FP32 vocabulary element. Within each record, the two servers agreed on the returned tokens, text and every score-vector digest.

## Warm decode

Times are median milliseconds from the first complete token event through the sixteenth. Each pair divides the default time by the candidate time for 15 decode steps. Ratios above one favor the candidate. Each order split contains four pairs.

| Record | Prompt IDs | Default ms | Paired ms | Median ratio | Wins | Default first | Paired first | Combined | Server ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1-mapped-time](raw/kvspread80-1-mapped-time.log.gz) | 2,049 | 1198.49 | 1053.27 | 1.0993× | 8/8 | 1.0829× | 1.1049× | 1.1137× | 1.0999× |
| [1-mapped-time](raw/kvspread80-1-mapped-time.log.gz) | 3,585 | 1980.32 | 1469.42 | 1.3161× | 8/8 | 1.3543× | 1.2516× | 1.2777× | 1.3161× |
| [2-mapped-time](raw/kvspread80-2-mapped-time.log.gz) | 2,049 | 687.78 | 646.36 | 1.0443× | 5/8 | 1.0632× | 1.0082× | 1.0209× | 1.0387× |
| [2-mapped-time](raw/kvspread80-2-mapped-time.log.gz) | 3,585 | 1022.36 | 889.55 | 1.1429× | 8/8 | 1.1617× | 1.0957× | 1.1399× | 1.1429× |
| [4-mapped-time](raw/kvspread80-4-mapped-time.log.gz) | 2,049 | 507.38 | 491.51 | 1.0439× | 4/8 | 0.8957× | 1.1907× | 1.0232× | 1.0370× |
| [4-mapped-time](raw/kvspread80-4-mapped-time.log.gz) | 3,585 | 770.98 | 621.65 | 1.1534× | 5/8 | 1.1534× | 1.1501× | 1.1739× | 1.1496× |

The combined ratio divides total measured wall time for each arm. The server ratio uses its reported generation interval. Aligned cache replays process one prompt token before the first delivery. Startup and first-token time fall outside this interval.

## Whole request and first token

Elapsed measurements include one-token prompt processing and streaming in a warm process. Whole-request ratios use eight matched pairs per length.

| Record | Prompt IDs | First default ms | First paired ms | Whole default ms | Whole paired ms | Median whole ratio | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1-mapped-time](raw/kvspread80-1-mapped-time.json.gz) | 2,049 | 81.47 | 70.43 | 1290.99 | 1125.06 | 1.1122× | 8/8 |
| [1-mapped-time](raw/kvspread80-1-mapped-time.json.gz) | 3,585 | 133.64 | 97.50 | 2125.64 | 1568.34 | 1.3164× | 8/8 |
| [2-mapped-time](raw/kvspread80-2-mapped-time.json.gz) | 2,049 | 55.32 | 47.51 | 748.19 | 694.21 | 1.0326× | 5/8 |
| [2-mapped-time](raw/kvspread80-2-mapped-time.json.gz) | 3,585 | 66.13 | 61.25 | 1088.82 | 949.51 | 1.1446× | 8/8 |
| [4-mapped-time](raw/kvspread80-4-mapped-time.json.gz) | 2,049 | 37.98 | 34.68 | 544.85 | 531.86 | 1.0377× | 4/8 |
| [4-mapped-time](raw/kvspread80-4-mapped-time.json.gz) | 3,585 | 49.60 | 46.34 | 828.43 | 676.77 | 1.1605× | 5/8 |
