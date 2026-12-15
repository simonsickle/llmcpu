# Full roster evidence

Each row compares the arms within one question. The repeated Name controls overlap with the all-field studies. They should not be pooled. A strict pass requires the exact expected ordered array, a natural stop and matching token and text digests. Instrumented runs additionally require equal FP32 row digests at every decision. Unmeasured means the original run had no logit trace.

| Run | Rows | Column | Scores | Same IDs | Same text and finish | Correct arms | Strict |
|---|---:|---|---|---|---|---:|---|
| [diagnosis44-original](runs/diagnosis44-original.json) | 24 | Name | unmeasured | no | no | 4/4 | FAIL |
| [diagnosis44-original](runs/diagnosis44-original.json) | 24 | City | unmeasured | yes | yes | 0/4 | FAIL |
| [diagnosis44-original](runs/diagnosis44-original.json) | 24 | Team | unmeasured | yes | yes | 0/4 | FAIL |
| [diagnosis44-original](runs/diagnosis44-original.json) | 24 | Desk | unmeasured | yes | yes | 0/4 | FAIL |
| [diagnosis44-cuts](runs/diagnosis44-cuts.json) | 24 | Name | unmeasured | no | no | 8/8 | FAIL |
| [diagnosis44-slots](runs/diagnosis44-slots.json) | 24 | Name | unmeasured | no | no | 6/6 | FAIL |
| [roster45-name](runs/roster45-name.json) | 24 | Name | equal | yes | yes | 4/4 | PASS |
| [roster45-both-baseline-name](runs/roster45-both-baseline-name.json) | 24 | Name | different | no | no | 4/4 | FAIL |
| [roster45-both-name](runs/roster45-both-name.json) | 24 | Name | equal | yes | yes | 4/4 | PASS |
| [roster45-both-full](runs/roster45-both-full.json) | 24 | Name | equal | yes | yes | 4/4 | PASS |
| [roster45-both-full](runs/roster45-both-full.json) | 24 | City | equal | yes | yes | 0/4 | FAIL |
| [roster45-both-full](runs/roster45-both-full.json) | 24 | Team | equal | yes | yes | 0/4 | FAIL |
| [roster45-both-full](runs/roster45-both-full.json) | 24 | Desk | equal | yes | yes | 0/4 | FAIL |
| [roster45-short-name](runs/roster45-short-name.json) | 12 | Name | equal | yes | yes | 4/4 | PASS |
| [roster45-both-short](runs/roster45-both-short.json) | 12 | Name | equal | yes | yes | 4/4 | PASS |
| [roster45-both-short](runs/roster45-both-short.json) | 12 | City | equal | yes | yes | 4/4 | PASS |
| [roster45-both-short](runs/roster45-both-short.json) | 12 | Team | equal | yes | yes | 0/4 | FAIL |
| [roster45-both-short](runs/roster45-both-short.json) | 12 | Desk | equal | yes | yes | 4/4 | PASS |
| [short-replay](runs/short-replay.json) | 12 | Name | equal | yes | yes | 4/4 | PASS |
| [short-replay](runs/short-replay.json) | 12 | City | equal | yes | yes | 4/4 | PASS |
| [short-replay](runs/short-replay.json) | 12 | Team | equal | yes | yes | 0/4 | FAIL |
| [short-replay](runs/short-replay.json) | 12 | Desk | equal | yes | yes | 4/4 | PASS |

## Incorrect arrays

An omission is reported only when hashing that precise subsequence of the public fixture reproduces the normalized answer hash. Row numbers exclude the header.

| Run | Field | Affected arms | Error |
|---|---|---|---|
| [diagnosis44-original](runs/diagnosis44-original.json) | City | cache, schema, direct, combined | missed row 13 |
| [diagnosis44-original](runs/diagnosis44-original.json) | Team | schema, combined, cache, direct | missed row 12 |
| [diagnosis44-original](runs/diagnosis44-original.json) | Desk | combined, direct, schema, cache | first 19 only |
| [roster45-both-full](runs/roster45-both-full.json) | City | cache, schema, direct, combined | missed row 13 |
| [roster45-both-full](runs/roster45-both-full.json) | Team | schema, combined, cache, direct | missed row 12 |
| [roster45-both-full](runs/roster45-both-full.json) | Desk | combined, direct, schema, cache | first 19 only |
| [roster45-both-short](runs/roster45-both-short.json) | Team | schema, combined, cache, direct | missed rows 10 and 11 |
| [short-replay](runs/short-replay.json) | Team | schema, combined, cache, direct | missed rows 10 and 11 |

## First Name decision in dual-probe runs

Prompt widths below are those processed for the question, excluding any prefix preparation. Scores are raw model outputs before grammar filtering. The full SHA-256 values are in the reports.

| Run | Arm | Widths | Top ID | Top score | Second ID | Second score | FP32 row hash |
|---|---|---:|---:|---:|---:|---:|---|
| [roster45-both-baseline-name](runs/roster45-both-baseline-name.json) | direct | 406 | 9640 | 29.324326 | 73594 | 29.242104 | `1e295d2dfba0` |
| [roster45-both-baseline-name](runs/roster45-both-baseline-name.json) | cache | 51 | 73594 | 29.295765 | 9640 | 29.275522 | `74f1654175b1` |
| [roster45-both-baseline-name](runs/roster45-both-baseline-name.json) | combined | 51 | 73594 | 29.295765 | 9640 | 29.275522 | `74f1654175b1` |
| [roster45-both-baseline-name](runs/roster45-both-baseline-name.json) | schema | 406 | 9640 | 29.324326 | 73594 | 29.242104 | `1e295d2dfba0` |
| [roster45-both-name](runs/roster45-both-name.json) | direct | 406 | 9640 | 29.324326 | 73594 | 29.242104 | `1e295d2dfba0` |
| [roster45-both-name](runs/roster45-both-name.json) | cache | 150 | 9640 | 29.324326 | 73594 | 29.242104 | `1e295d2dfba0` |
| [roster45-both-name](runs/roster45-both-name.json) | combined | 150 | 9640 | 29.324326 | 73594 | 29.242104 | `1e295d2dfba0` |
| [roster45-both-name](runs/roster45-both-name.json) | schema | 406 | 9640 | 29.324326 | 73594 | 29.242104 | `1e295d2dfba0` |
| [roster45-both-full](runs/roster45-both-full.json) | direct | 406 | 9640 | 29.324326 | 73594 | 29.242104 | `1e295d2dfba0` |
| [roster45-both-full](runs/roster45-both-full.json) | cache | 150 | 9640 | 29.324326 | 73594 | 29.242104 | `1e295d2dfba0` |
| [roster45-both-full](runs/roster45-both-full.json) | combined | 150 | 9640 | 29.324326 | 73594 | 29.242104 | `1e295d2dfba0` |
| [roster45-both-full](runs/roster45-both-full.json) | schema | 406 | 9640 | 29.324326 | 73594 | 29.242104 | `1e295d2dfba0` |
| [roster45-both-short](runs/roster45-both-short.json) | direct | 243 | 73594 | 29.486610 | 9640 | 28.655392 | `4533ceaf4d23` |
| [roster45-both-short](runs/roster45-both-short.json) | cache | 115 | 73594 | 29.486610 | 9640 | 28.655392 | `4533ceaf4d23` |
| [roster45-both-short](runs/roster45-both-short.json) | combined | 115 | 73594 | 29.486610 | 9640 | 28.655392 | `4533ceaf4d23` |
| [roster45-both-short](runs/roster45-both-short.json) | schema | 243 | 73594 | 29.486610 | 9640 | 28.655392 | `4533ceaf4d23` |

## All arms

Batches count the target server calls that produce answers. They exclude the optional setup-only completion. Unused columns were evaluated on a branch that the target did not commit. Rejected positions remain in the raw reports. The final column abbreviates the SHA-256 of all delivered IDs, including any hidden or terminal IDs.

## [diagnosis44-original](runs/diagnosis44-original.json)

qwen3-0.6b with 24 staff rows.

| Field | Arm | Prompt IDs reused / processed | State | Answer IDs | Correct | Accepted / offered | Source extensions | Answer batches | Unused columns | Answer ID hash |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---|
| Name | direct | 0 / 406 | — | 121 | pass | 0 / 0 | 0 | — | — | `cf86472610af` |
| Name | cache | 355 / 51 | save | 99 | pass | 0 / 0 | 0 | — | — | `1a5634658827` |
| Name | combined | 355 / 51 | save | 99 | pass | 78 / 86 | 6 | — | — | `1a5634658827` |
| Name | schema | 0 / 406 | — | 121 | pass | 102 / 102 | 7 | — | — | `cf86472610af` |
| City | cache | 355 / 51 | restore | 95 | missed row 13 | 0 / 0 | 0 | — | — | `b168e96a0e45` |
| City | schema | 0 / 406 | — | 95 | missed row 13 | 72 / 89 | 6 | — | — | `b168e96a0e45` |
| City | direct | 0 / 406 | — | 95 | missed row 13 | 0 / 0 | 0 | — | — | `b168e96a0e45` |
| City | combined | 355 / 51 | restore | 95 | missed row 13 | 72 / 89 | 6 | — | — | `b168e96a0e45` |
| Team | schema | 0 / 406 | — | 115 | missed row 12 | 93 / 97 | 7 | — | — | `a2fb28087097` |
| Team | combined | 355 / 51 | restore | 115 | missed row 12 | 93 / 97 | 7 | — | — | `a2fb28087097` |
| Team | cache | 355 / 51 | restore | 115 | missed row 12 | 0 / 0 | 0 | — | — | `a2fb28087097` |
| Team | direct | 0 / 406 | — | 115 | missed row 12 | 0 / 0 | 0 | — | — | `a2fb28087097` |
| Desk | combined | 355 / 51 | restore | 136 | first 19 only | 110 / 125 | 8 | — | — | `6c5d7de44282` |
| Desk | direct | 0 / 406 | — | 136 | first 19 only | 0 / 0 | 0 | — | — | `6c5d7de44282` |
| Desk | schema | 0 / 406 | — | 136 | first 19 only | 110 / 125 | 8 | — | — | `6c5d7de44282` |
| Desk | cache | 355 / 51 | restore | 136 | first 19 only | 0 / 0 | 0 | — | — | `6c5d7de44282` |

## [diagnosis44-cuts](runs/diagnosis44-cuts.json)

qwen3-0.6b with 24 staff rows.

| Field | Arm | Prompt IDs reused / processed | State | Answer IDs | Correct | Accepted / offered | Source extensions | Answer batches | Unused columns | Answer ID hash |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---|
| Name | direct | 0 / 406 | — | 121 | pass | 0 / 0 | 0 | — | — | `cf86472610af` |
| Name | cache | 355 / 51 | save | 99 | pass | 0 / 0 | 0 | — | — | `1a5634658827` |
| Name | cut32 | 352 / 54 | save | 99 | pass | 0 / 0 | 0 | — | — | `1a5634658827` |
| Name | cut64 | 320 / 86 | save | 121 | pass | 0 / 0 | 0 | — | — | `cf86472610af` |
| Name | cut128 | 256 / 150 | save | 121 | pass | 0 / 0 | 0 | — | — | `cf86472610af` |
| Name | u256-direct | 0 / 406 | — | 121 | pass | 0 / 0 | 0 | — | — | `cf86472610af` |
| Name | u256-cache | 355 / 51 | save | 99 | pass | 0 / 0 | 0 | — | — | `1a5634658827` |
| Name | u256-cut256 | 256 / 150 | save | 121 | pass | 0 / 0 | 0 | — | — | `cf86472610af` |

## [diagnosis44-slots](runs/diagnosis44-slots.json)

qwen3-0.6b with 24 staff rows.

| Field | Arm | Prompt IDs reused / processed | State | Answer IDs | Correct | Accepted / offered | Source extensions | Answer batches | Unused columns | Answer ID hash |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---|
| Name | direct | 0 / 406 | — | 121 | pass | 0 / 0 | 0 | — | — | `cf86472610af` |
| Name | empty | 0 / 406 | — | 121 | pass | 0 / 0 | 0 | — | — | `cf86472610af` |
| Name | ram | 355 / 51 | RAM | 99 | pass | 0 / 0 | 0 | — | — | `1a5634658827` |
| Name | cache | 355 / 51 | save | 99 | pass | 0 / 0 | 0 | — | — | `1a5634658827` |
| Name | restored | 355 / 51 | restore | 99 | pass | 0 / 0 | 0 | — | — | `1a5634658827` |
| Name | reset | 0 / 406 | save | 121 | pass | 0 / 0 | 0 | — | — | `cf86472610af` |

## [roster45-name](runs/roster45-name.json)

qwen3-0.6b with 24 staff rows.

| Field | Arm | Prompt IDs reused / processed | State | Answer IDs | Correct | Accepted / offered | Source extensions | Answer batches | Unused columns | Answer ID hash |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---|
| Name | direct | 0 / 406 | — | 121 | pass | 0 / 0 | 0 | 121 | 0 | `cf86472610af` |
| Name | cache | 256 / 150 | save | 121 | pass | 0 / 0 | 0 | 121 | 0 | `cf86472610af` |
| Name | combined | 256 / 150 | save | 121 | pass | 102 / 102 | 7 | 19 | 0 | `cf86472610af` |
| Name | schema | 0 / 406 | — | 121 | pass | 102 / 102 | 7 | 19 | 0 | `cf86472610af` |

## [roster45-both-baseline-name](runs/roster45-both-baseline-name.json)

qwen3-0.6b with 24 staff rows.

| Field | Arm | Prompt IDs reused / processed | State | Answer IDs | Correct | Accepted / offered | Source extensions | Answer batches | Unused columns | Answer ID hash |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---|
| Name | direct | 0 / 406 | — | 121 | pass | 0 / 0 | 0 | 121 | 0 | `cf86472610af` |
| Name | cache | 355 / 51 | save | 99 | pass | 0 / 0 | 0 | 99 | 0 | `1a5634658827` |
| Name | combined | 355 / 51 | save | 99 | pass | 78 / 86 | 6 | 21 | 8 | `1a5634658827` |
| Name | schema | 0 / 406 | — | 121 | pass | 102 / 102 | 7 | 19 | 0 | `cf86472610af` |

## [roster45-both-name](runs/roster45-both-name.json)

qwen3-0.6b with 24 staff rows.

| Field | Arm | Prompt IDs reused / processed | State | Answer IDs | Correct | Accepted / offered | Source extensions | Answer batches | Unused columns | Answer ID hash |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---|
| Name | direct | 0 / 406 | — | 121 | pass | 0 / 0 | 0 | 121 | 0 | `cf86472610af` |
| Name | cache | 256 / 150 | save | 121 | pass | 0 / 0 | 0 | 121 | 0 | `cf86472610af` |
| Name | combined | 256 / 150 | save | 121 | pass | 102 / 102 | 7 | 19 | 0 | `cf86472610af` |
| Name | schema | 0 / 406 | — | 121 | pass | 102 / 102 | 7 | 19 | 0 | `cf86472610af` |

## [roster45-both-full](runs/roster45-both-full.json)

qwen3-0.6b with 24 staff rows.

| Field | Arm | Prompt IDs reused / processed | State | Answer IDs | Correct | Accepted / offered | Source extensions | Answer batches | Unused columns | Answer ID hash |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---|
| Name | direct | 0 / 406 | — | 121 | pass | 0 / 0 | 0 | 121 | 0 | `cf86472610af` |
| Name | cache | 256 / 150 | save | 121 | pass | 0 / 0 | 0 | 121 | 0 | `cf86472610af` |
| Name | combined | 256 / 150 | save | 121 | pass | 102 / 102 | 7 | 19 | 0 | `cf86472610af` |
| Name | schema | 0 / 406 | — | 121 | pass | 102 / 102 | 7 | 19 | 0 | `cf86472610af` |
| City | cache | 256 / 150 | restore | 95 | missed row 13 | 0 / 0 | 0 | 95 | 0 | `b168e96a0e45` |
| City | schema | 0 / 406 | — | 95 | missed row 13 | 72 / 89 | 6 | 23 | 17 | `b168e96a0e45` |
| City | direct | 0 / 406 | — | 95 | missed row 13 | 0 / 0 | 0 | 95 | 0 | `b168e96a0e45` |
| City | combined | 256 / 150 | restore | 95 | missed row 13 | 72 / 89 | 6 | 23 | 17 | `b168e96a0e45` |
| Team | schema | 0 / 406 | — | 115 | missed row 12 | 93 / 97 | 7 | 22 | 4 | `a2fb28087097` |
| Team | combined | 256 / 150 | restore | 115 | missed row 12 | 93 / 97 | 7 | 22 | 4 | `a2fb28087097` |
| Team | cache | 256 / 150 | restore | 115 | missed row 12 | 0 / 0 | 0 | 115 | 0 | `a2fb28087097` |
| Team | direct | 0 / 406 | — | 115 | missed row 12 | 0 / 0 | 0 | 115 | 0 | `a2fb28087097` |
| Desk | combined | 256 / 150 | restore | 136 | first 19 only | 110 / 125 | 8 | 26 | 15 | `6c5d7de44282` |
| Desk | direct | 0 / 406 | — | 136 | first 19 only | 0 / 0 | 0 | 136 | 0 | `6c5d7de44282` |
| Desk | schema | 0 / 406 | — | 136 | first 19 only | 110 / 125 | 8 | 26 | 15 | `6c5d7de44282` |
| Desk | cache | 256 / 150 | restore | 136 | first 19 only | 0 / 0 | 0 | 136 | 0 | `6c5d7de44282` |

## [roster45-short-name](runs/roster45-short-name.json)

qwen3-0.6b with 12 staff rows.

| Field | Arm | Prompt IDs reused / processed | State | Answer IDs | Correct | Accepted / offered | Source extensions | Answer batches | Unused columns | Answer ID hash |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---|
| Name | direct | 0 / 243 | — | 51 | pass | 0 / 0 | 0 | 51 | 0 | `c2357abc0ba8` |
| Name | cache | 128 / 115 | save | 51 | pass | 0 / 0 | 0 | 51 | 0 | `c2357abc0ba8` |
| Name | combined | 128 / 115 | save | 51 | pass | 33 / 41 | 3 | 18 | 8 | `c2357abc0ba8` |
| Name | schema | 0 / 243 | — | 51 | pass | 33 / 41 | 3 | 18 | 8 | `c2357abc0ba8` |

## [roster45-both-short](runs/roster45-both-short.json)

qwen3-0.6b with 12 staff rows.

| Field | Arm | Prompt IDs reused / processed | State | Answer IDs | Correct | Accepted / offered | Source extensions | Answer batches | Unused columns | Answer ID hash |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---|
| Name | direct | 0 / 243 | — | 51 | pass | 0 / 0 | 0 | 51 | 0 | `c2357abc0ba8` |
| Name | cache | 128 / 115 | save | 51 | pass | 0 / 0 | 0 | 51 | 0 | `c2357abc0ba8` |
| Name | combined | 128 / 115 | save | 51 | pass | 33 / 41 | 3 | 18 | 8 | `c2357abc0ba8` |
| Name | schema | 0 / 243 | — | 51 | pass | 33 / 41 | 3 | 18 | 8 | `c2357abc0ba8` |
| City | cache | 128 / 115 | restore | 52 | pass | 0 / 0 | 0 | 52 | 0 | `01a502ccf5b1` |
| City | schema | 0 / 243 | — | 52 | pass | 36 / 42 | 3 | 16 | 6 | `01a502ccf5b1` |
| City | direct | 0 / 243 | — | 52 | pass | 0 / 0 | 0 | 52 | 0 | `01a502ccf5b1` |
| City | combined | 128 / 115 | restore | 52 | pass | 36 / 42 | 3 | 16 | 6 | `01a502ccf5b1` |
| Team | schema | 0 / 243 | — | 45 | missed rows 10 and 11 | 27 / 38 | 2 | 18 | 11 | `c4dfacf980e0` |
| Team | combined | 128 / 115 | restore | 45 | missed rows 10 and 11 | 27 / 38 | 2 | 18 | 11 | `c4dfacf980e0` |
| Team | cache | 128 / 115 | restore | 45 | missed rows 10 and 11 | 0 / 0 | 0 | 45 | 0 | `c4dfacf980e0` |
| Team | direct | 0 / 243 | — | 45 | missed rows 10 and 11 | 0 / 0 | 0 | 45 | 0 | `c4dfacf980e0` |
| Desk | combined | 128 / 115 | restore | 77 | pass | 53 / 59 | 4 | 24 | 6 | `aade18a40382` |
| Desk | direct | 0 / 243 | — | 77 | pass | 0 / 0 | 0 | 77 | 0 | `aade18a40382` |
| Desk | schema | 0 / 243 | — | 77 | pass | 53 / 59 | 4 | 24 | 6 | `aade18a40382` |
| Desk | cache | 128 / 115 | restore | 77 | pass | 0 / 0 | 0 | 77 | 0 | `aade18a40382` |

## [short-replay](runs/short-replay.json)

qwen3-0.6b with 12 staff rows.

| Field | Arm | Prompt IDs reused / processed | State | Answer IDs | Correct | Accepted / offered | Source extensions | Answer batches | Unused columns | Answer ID hash |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---|
| Name | direct | 0 / 243 | — | 51 | pass | 0 / 0 | 0 | 51 | 0 | `c2357abc0ba8` |
| Name | cache | 128 / 115 | save | 51 | pass | 0 / 0 | 0 | 51 | 0 | `c2357abc0ba8` |
| Name | combined | 128 / 115 | save | 51 | pass | 33 / 41 | 3 | 18 | 8 | `c2357abc0ba8` |
| Name | schema | 0 / 243 | — | 51 | pass | 33 / 41 | 3 | 18 | 8 | `c2357abc0ba8` |
| City | cache | 128 / 115 | restore | 52 | pass | 0 / 0 | 0 | 52 | 0 | `01a502ccf5b1` |
| City | schema | 0 / 243 | — | 52 | pass | 36 / 42 | 3 | 16 | 6 | `01a502ccf5b1` |
| City | direct | 0 / 243 | — | 52 | pass | 0 / 0 | 0 | 52 | 0 | `01a502ccf5b1` |
| City | combined | 128 / 115 | restore | 52 | pass | 36 / 42 | 3 | 16 | 6 | `01a502ccf5b1` |
| Team | schema | 0 / 243 | — | 45 | missed rows 10 and 11 | 27 / 38 | 2 | 18 | 11 | `c4dfacf980e0` |
| Team | combined | 128 / 115 | restore | 45 | missed rows 10 and 11 | 27 / 38 | 2 | 18 | 11 | `c4dfacf980e0` |
| Team | cache | 128 / 115 | restore | 45 | missed rows 10 and 11 | 0 / 0 | 0 | 45 | 0 | `c4dfacf980e0` |
| Team | direct | 0 / 243 | — | 45 | missed rows 10 and 11 | 0 / 0 | 0 | 45 | 0 | `c4dfacf980e0` |
| Desk | combined | 128 / 115 | restore | 77 | pass | 53 / 59 | 4 | 24 | 6 | `aade18a40382` |
| Desk | direct | 0 / 243 | — | 77 | pass | 0 / 0 | 0 | 77 | 0 | `aade18a40382` |
| Desk | schema | 0 / 243 | — | 77 | pass | 53 / 59 | 4 | 24 | 6 | `aade18a40382` |
| Desk | cache | 128 / 115 | restore | 77 | pass | 0 / 0 | 0 | 77 | 0 | `aade18a40382` |
