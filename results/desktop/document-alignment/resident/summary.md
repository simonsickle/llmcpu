# Warm structured requests on Qwen3 0.6B Q8_0

All runs used three CPU workers, mapped weights and one slot. Warm-up and reset are checked separately. Each link opens a gzip-compressed JSON record or its console transcript.

## Wall time

Medians are in seconds. Each ratio is the median of the within-pair ratios of control to partial. Both arms use the same schema drafter. Queue times sum the four streamed requests, including the first full prompt. The first-output row sums the four times to first chunk. Setup is excluded. A dash means the correctness filter yielded no eligible comparison.

### [resident84-12-time-fresh](raw/resident84-12-time-fresh.json.gz) · [Console](raw/resident84-12-time-fresh.log)

Uses the [resident84-12-proof proof](raw/resident84-12-proof.json.gz).

| Requests | Fresh | Partial | Paired speedup | Faster pairs |
|---|---:|---:|---:|---:|
| All requests | 5.382 | 3.953 | 1.388× | 4/4 |
| Correct values | 4.164 | 3.105 | 1.342× | 4/4 |
| Fully compliant | — | — | — | — |
| Sum of first-output times | 3.102 | 1.693 | 1.860× | 4/4 |

| Pair | First arm | First question, control | First question, partial | Remaining questions, control | Remaining questions, partial |
|---|---|---:|---:|---:|---:|
| 1 | fresh-probe | 1.553 | 1.214 | 3.771 | 2.842 |
| 2 | partial-probe | 1.406 | 1.257 | 4.780 | 3.091 |
| 3 | partial-probe | 1.236 | 1.300 | 3.800 | 2.396 |
| 4 | fresh-probe | 1.321 | 1.207 | 4.119 | 2.642 |

### [resident84-24-time-blocks](raw/resident84-24-time-blocks.json.gz) · [Console](raw/resident84-24-time-blocks.log)

Uses the [resident84-24-proof-square proof](raw/resident84-24-proof-square.json.gz).

| Requests | Whole blocks | Partial | Paired speedup | Faster pairs |
|---|---:|---:|---:|---:|
| All requests | 7.961 | 7.259 | 1.041× | 4/4 |
| Correct values | 1.836 | 1.693 | 1.085× | 3/4 |
| Fully compliant | 1.836 | 1.693 | 1.085× | 3/4 |
| Sum of first-output times | 2.968 | 2.349 | 1.256× | 4/4 |

| Pair | First arm | First question, control | First question, partial | Remaining questions, control | Remaining questions, partial |
|---|---|---:|---:|---:|---:|
| 1 | blocks-probe | 3.196 | 2.554 | 5.998 | 4.408 |
| 2 | partial-probe | 2.572 | 2.533 | 5.906 | 5.464 |
| 3 | partial-probe | 2.538 | 2.717 | 4.905 | 4.629 |
| 4 | blocks-probe | 2.411 | 2.633 | 4.915 | 4.538 |

### [resident84-inventory-time-blocks](raw/resident84-inventory-time-blocks.json.gz) · [Console](raw/resident84-inventory-time-blocks.log)

Uses the [resident84-inventory-proof proof](raw/resident84-inventory-proof.json.gz).

| Requests | Whole blocks | Partial | Paired speedup | Faster pairs |
|---|---:|---:|---:|---:|
| All requests | 17.130 | 15.869 | 1.083× | 4/4 |
| Correct values | 6.977 | 6.115 | 1.166× | 4/4 |
| Fully compliant | 6.977 | 6.115 | 1.166× | 4/4 |
| Sum of first-output times | 4.761 | 4.012 | 1.201× | 4/4 |

| Pair | First arm | First question, control | First question, partial | Remaining questions, control | Remaining questions, partial |
|---|---|---:|---:|---:|---:|
| 1 | blocks-probe | 5.095 | 5.188 | 12.412 | 10.397 |
| 2 | partial-probe | 5.062 | 5.147 | 12.337 | 11.191 |
| 3 | partial-probe | 4.889 | 5.081 | 11.972 | 10.245 |
| 4 | blocks-probe | 4.675 | 5.045 | 11.723 | 11.107 |

## Decision checks

These runs hash every scored position. Counts are totals for each arm, including any wrong answers. A call means one server batch that produced at least one delivered ID. The final prompt evaluation counts as a call. Discarded positions are scored beyond the last accepted prefix. Column trials are included in the overall draft acceptance totals.

Every square runs each cached policy in four question orders with a fresh first question per group. Its uncached reference runs one order. Compare totals only across equal request counts. The controls include internal plain requests, repeated questions and an intentional length cap.

### [resident84-12-proof](raw/resident84-12-proof.json.gz) · [Console](raw/resident84-12-proof.log)

| Arm | Requests | Evaluated / full prompt IDs | Target calls | Output IDs | Matched FP32 values | Accepted / offered | Discarded | Correct values | Fully compliant |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| default-direct | 4 | 972 / 972 | 225 | 225 | 34,185,600 | 0 / 0 | 0 | 3 | 0 |
| fresh-direct | 4 | 972 / 972 | 225 | 225 | 34,185,600 | 0 / 0 | 0 | 3 | 0 |
| partial-direct | 4 | 444 / 972 | 225 | 225 | 34,185,600 | 0 / 0 | 0 | 3 | 0 |
| fresh-probe | 4 | 972 / 972 | 55 | 225 | 34,185,600 | 170 / 203 | 33 | 3 | 0 |
| blocks-probe | 4 | 972 / 972 | 55 | 225 | 34,185,600 | 170 / 203 | 33 | 3 | 0 |
| partial-probe | 4 | 444 / 972 | 55 | 225 | 34,185,600 | 170 / 203 | 33 | 3 | 0 |

The first partial-reuse group follows. The direct reference and both reuse policies must agree on all answers and grades.

| Request | Reused | Prompt IDs left | Target calls | Early column IDs accepted / offered | Correct values | Fully compliant |
|---|---:|---:|---:|---:|---|---|
| 12-Name | 0 | 243 | 13 | 6 / 6 | Yes | No |
| 12-City | 176 | 67 | 13 | 6 / 6 | Yes | No |
| 12-Team | 176 | 67 | 13 | 7 / 7 | No | No |
| 12-Desk | 176 | 67 | 16 | 10 / 10 | Yes | No |

### [resident84-12-proof-avx2](raw/resident84-12-proof-avx2.json.gz) · [Console](raw/resident84-12-proof-avx2.log)

| Arm | Requests | Evaluated / full prompt IDs | Target calls | Output IDs | Matched FP32 values | Accepted / offered | Discarded | Correct values | Fully compliant |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| default-direct | 4 | 972 / 972 | 225 | 225 | 34,185,600 | 0 / 0 | 0 | 3 | 0 |
| fresh-direct | 4 | 972 / 972 | 225 | 225 | 34,185,600 | 0 / 0 | 0 | 3 | 0 |
| partial-direct | 4 | 444 / 972 | 225 | 225 | 34,185,600 | 0 / 0 | 0 | 3 | 0 |
| fresh-probe | 4 | 972 / 972 | 55 | 225 | 34,185,600 | 170 / 203 | 33 | 3 | 0 |
| blocks-probe | 4 | 972 / 972 | 55 | 225 | 34,185,600 | 170 / 203 | 33 | 3 | 0 |
| partial-probe | 4 | 444 / 972 | 55 | 225 | 34,185,600 | 170 / 203 | 33 | 3 | 0 |

The first partial-reuse group follows. The direct reference and both reuse policies must agree on all answers and grades.

| Request | Reused | Prompt IDs left | Target calls | Early column IDs accepted / offered | Correct values | Fully compliant |
|---|---:|---:|---:|---:|---|---|
| 12-Name | 0 | 243 | 13 | 6 / 6 | Yes | No |
| 12-City | 176 | 67 | 13 | 6 / 6 | Yes | No |
| 12-Team | 176 | 67 | 13 | 7 / 7 | No | No |
| 12-Desk | 176 | 67 | 16 | 10 / 10 | Yes | No |

### [resident84-24-proof-square](raw/resident84-24-proof-square.json.gz) · [Console](raw/resident84-24-proof-square.log)

| Arm | Requests | Evaluated / full prompt IDs | Target calls | Output IDs | Matched FP32 values | Accepted / offered | Discarded | Correct values | Fully compliant |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| default-direct | 4 | 1,624 / 1,624 | 467 | 467 | 70,954,112 | 0 / 0 | 0 | 1 | 1 |
| fresh-direct | 4 | 1,624 / 1,624 | 467 | 467 | 70,954,112 | 0 / 0 | 0 | 1 | 1 |
| partial-direct | 16 | 2,464 / 6,496 | 1,868 | 1,868 | 283,816,448 | 0 / 0 | 0 | 4 | 4 |
| fresh-probe | 4 | 1,624 / 1,624 | 72 | 467 | 70,954,112 | 395 / 422 | 27 | 1 | 1 |
| blocks-probe | 16 | 3,424 / 6,496 | 288 | 1,868 | 283,816,448 | 1580 / 1688 | 108 | 4 | 4 |
| partial-probe | 16 | 2,464 / 6,496 | 288 | 1,868 | 283,816,448 | 1580 / 1688 | 108 | 4 | 4 |

The first partial-reuse group follows. The direct reference and both reuse policies must agree on all answers and grades.

| Request | Reused | Prompt IDs left | Target calls | Early column IDs accepted / offered | Correct values | Fully compliant |
|---|---:|---:|---:|---:|---|---|
| 24-Name | 0 | 406 | 16 | 6 / 6 | Yes | Yes |
| 24-City | 336 | 70 | 20 | 6 / 6 | No | No |
| 24-Team | 336 | 70 | 18 | 7 / 7 | No | No |
| 24-Desk | 336 | 70 | 18 | 10 / 10 | No | No |

### [resident84-controls-proof](raw/resident84-controls-proof.json.gz) · [Console](raw/resident84-controls-proof.log)

| Arm | Requests | Evaluated / full prompt IDs | Target calls | Output IDs | Matched FP32 values | Accepted / offered | Discarded | Correct values | Fully compliant |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| default-direct | 10 | 2,865 / 2,865 | 618 | 618 | 93,896,448 | 0 / 0 | 0 | 7 | 2 |
| fresh-direct | 10 | 2,865 / 2,865 | 618 | 618 | 93,896,448 | 0 / 0 | 0 | 7 | 2 |
| partial-direct | 10 | 1,489 / 2,865 | 618 | 618 | 93,896,448 | 0 / 0 | 0 | 7 | 2 |
| fresh-probe | 10 | 2,865 / 2,865 | 128 | 618 | 93,896,448 | 490 / 544 | 54 | 7 | 2 |
| blocks-probe | 10 | 2,353 / 2,865 | 128 | 618 | 93,896,448 | 490 / 544 | 54 | 7 | 2 |
| partial-probe | 10 | 1,825 / 2,865 | 128 | 618 | 93,896,448 | 490 / 544 | 54 | 7 | 2 |

The first partial-reuse group follows. The direct reference and both reuse policies must agree on all answers and grades.

| Request | Reused | Prompt IDs left | Target calls | Early column IDs accepted / offered | Correct values | Fully compliant |
|---|---:|---:|---:|---:|---|---|
| 12-Name | 0 | 243 | 13 | 6 / 6 | Yes | No |
| 12-Name | 176 | 67 | 13 | 6 / 6 | Yes | No |
| 12-City | 176 | 67 | 13 | 6 / 6 | Yes | No |
| changed-Name | 16 | 227 | 13 | 6 / 6 | Yes | No |
| 24-Name | 0 | 406 | 16 | 6 / 6 | Yes | Yes |
| 24-City | 336 | 70 | 20 | 6 / 6 | No | No |
| limit | 336 | 70 | 7 | — | No | No |
| 24-Desk | 0 | 406 | 18 | 10 / 10 | No | No |
| plain | 0 | 26 | 2 | — | Yes | Yes |
| 12-Name | 0 | 243 | 13 | 6 / 6 | Yes | No |

### [resident84-inventory-proof](raw/resident84-inventory-proof.json.gz) · [Console](raw/resident84-inventory-proof.log)

| Arm | Requests | Evaluated / full prompt IDs | Target calls | Output IDs | Matched FP32 values | Accepted / offered | Discarded | Correct values | Fully compliant |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| default-direct | 4 | 2,792 / 2,792 | 661 | 661 | 100,429,696 | 0 / 0 | 0 | 2 | 2 |
| fresh-direct | 4 | 2,792 / 2,792 | 661 | 661 | 100,429,696 | 0 / 0 | 0 | 2 | 2 |
| partial-direct | 4 | 920 / 2,792 | 661 | 661 | 100,429,696 | 0 / 0 | 0 | 2 | 2 |
| fresh-probe | 4 | 2,792 / 2,792 | 338 | 661 | 100,429,696 | 323 / 339 | 16 | 2 | 2 |
| blocks-probe | 4 | 1,256 / 2,792 | 338 | 661 | 100,429,696 | 323 / 339 | 16 | 2 | 2 |
| partial-probe | 4 | 920 / 2,792 | 338 | 661 | 100,429,696 | 323 / 339 | 16 | 2 | 2 |

The first partial-reuse group follows. The direct reference and both reuse policies must agree on all answers and grades.

| Request | Reused | Prompt IDs left | Target calls | Early column IDs accepted / offered | Correct values | Fully compliant |
|---|---:|---:|---:|---:|---|---|
| Alias | 0 | 698 | 95 | — | No | No |
| Repository | 624 | 74 | 153 | — | No | No |
| Filename | 624 | 74 | 60 | 15 / 15 | Yes | Yes |
| Bytes | 624 | 74 | 30 | 15 / 15 | Yes | Yes |
