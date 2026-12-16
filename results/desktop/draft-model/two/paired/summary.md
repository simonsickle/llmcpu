# Combining two draft inputs for Qwen3 4B

[Method and decision rule](README.md) · [All comparisons](captures.json) · [Server build](build.json) · [Draft conversion](conversion.json)

All three settings request the four-row path on AVX-512. A generates directly. B adds the 0.6B draft and split two-input products. C uses the same settings as B and combines a pending draft cache update with the next proposal.

**C did not meet the full decision rule.** Pairing ran in 6 of 6 measured rounds. Across the three requests the paired first-to-last ratio for C was 1.2414× against direct generation and 1.1113× against an immediate draft update. Ratios above one favor C.

## Target verification

Within each CPU mode, every setting reproduced the direct prompt IDs, delivered IDs, text, stops and every committed score digest. The two draft settings also made the same decisions. Counts include the warm-up and reset, so each row covers 156 committed tokens. Unused target rows are excluded from the FP32 comparison.

| CPU | Log | Setting | Target calls | Accepted / offered | Paired updates | Unused rows | FP32 scores checked |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [AVX-512 VNNI](raw/pair242-check.json.gz) | [Log](raw/pair242-check.log.gz) | A | 156 | — | 0 | 0 | 23,702,016 |
| [AVX-512 VNNI](raw/pair242-check.json.gz) | [Log](raw/pair242-check.log.gz) | B | 92 | 64 / 82 | 0 | 18 | 23,702,016 |
| [AVX-512 VNNI](raw/pair242-check.json.gz) | [Log](raw/pair242-check.log.gz) | C | 92 | 64 / 82 | 59 | 18 | 23,702,016 |
| [AVX2](raw/pair242-avx2.json.gz) | [Log](raw/pair242-avx2.log.gz) | A | 156 | — | 0 | 0 | 23,702,016 |
| [AVX2](raw/pair242-avx2.json.gz) | [Log](raw/pair242-avx2.log.gz) | B | 92 | 64 / 82 | 0 | 18 | 23,702,016 |
| [AVX2](raw/pair242-avx2.json.gz) | [Log](raw/pair242-avx2.log.gz) | C | 92 | 64 / 82 | 59 | 18 | 23,702,016 |

Across CPU modes, answers matched, score digests matched and proposal decisions matched. Only within-mode equality was required.

## Six AVX-512 VNNI rounds

[Original timings](raw/pair242-time.json.gz) · [Log](raw/pair242-time.log.gz)

Each round used one process at a time. The numbers below exclude startup, warm-up and reset. Each setting delivered the same 144 tokens across three requests. First-token, first-to-last and complete times are medians of the three summed intervals in each round. Complete time includes prompt processing and stream closure.

| Setting | First tokens, ms | First to last, ms | Complete, ms | Decode ms/token | Complete ms/token | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 2,182.59 | 11,760.59 | 13,964.18 | 83.408 | 96.973 | 11.99 |
| B | 2,395.23 | 10,748.74 | 13,085.50 | 76.232 | 90.872 | 13.12 |
| C | 2,429.88 | 10,234.38 | 12,625.89 | 72.584 | 87.680 | 13.78 |

First-to-last rates use the 141 tokens following the first tokens. Complete rates use all 144. Timing retained token IDs and proposal decisions and omitted score logging.

### Paired comparisons

Each cell compares times within a round before taking a median. Left/right gives the ratio of durations. Wins count strict improvements for the right setting. The order columns split six rounds into groups of three. Overall divides summed durations. The screen combines all criteria in the method. Pairing must also run in every C round.

| Left/right | First token | Complete | First to last | Wins | Left first | Right first | Overall | Lowest task | Screen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A/B | 0.9023× | 1.0381× | 1.0806× | 5/6 | 1.2965× | 1.0724× | 1.1251× | 0.9593× | Miss |
| A/C | 0.8849× | 1.1657× | 1.2414× | 6/6 | 1.2594× | 1.0681× | 1.2109× | 0.9835× | Pass |
| B/C | 0.9915× | 1.0954× | 1.1113× | 4/6 | 1.1237× | 0.9961× | 1.0763× | 1.0250× | Miss |

Wins, order, overall and the lowest task ratio use first-to-last durations.

### Draft cache updates

Each accepted proposal leaves one cache update. B runs it immediately. C handles it in the next draft pass if one remains in the request. Counts below cover a single round and were identical across all six. No warm-up or reset is counted.

| Task | B separate | C separate | C paired |
| --- | ---: | ---: | ---: |
| prose | 16 | 1 | 15 |
| code | 23 | 1 | 22 |
| copy | 23 | 1 | 22 |
| total | 62 | 3 | 59 |

### Cost per confirmed token

Each one-token proposal confirms one output after a rejection or two after acceptance. The window cost sums draft and verification timers before dividing by confirmed outputs. These internal measurements exclude initial prompt processing and any final unpaired step. The client’s first-to-last measurement includes that step. Column medians may come from different rounds.

| Task | Setting | Accepted / offered | Tokens/window | Draft ms/window | Verify ms/window | Window ms/token | Unpaired | Decode ms/token |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | B | 16 / 30 | 1.533 | 17.516 | 116.535 | 87.016 | 1 | 87.007 |
| prose | C | 16 / 30 | 1.533 | 18.289 | 111.560 | 84.569 | 1 | 85.303 |
| code | B | 23 / 23 | 2.000 | 16.235 | 125.244 | 70.856 | 1 | 71.630 |
| code | C | 23 / 23 | 2.000 | 18.973 | 110.491 | 64.322 | 1 | 64.734 |
| copy | B | 23 / 23 | 2.000 | 16.759 | 126.678 | 71.718 | 1 | 72.832 |
| copy | C | 23 / 23 | 2.000 | 21.836 | 121.316 | 72.073 | 1 | 72.786 |
| total | B | 62 / 76 | 1.816 | 16.717 | 120.413 | 75.595 | 3 | 76.232 |
| total | C | 62 / 76 | 1.816 | 19.340 | 110.859 | 71.889 | 3 | 72.584 |

### Individual requests

Each prompt requested 48 tokens. Decode costs use 47 continuation tokens. A/C includes the draft. B/C isolates the paired update.

| Task | A ms/token | B ms/token | C ms/token | A/C decode | A/C complete | B/C decode | B/C complete |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | 81.094 | 87.007 | 85.303 | 0.9835× | 0.9538× | 1.0797× | 1.0654× |
| code | 83.590 | 71.630 | 64.734 | 1.3029× | 1.2377× | 1.1214× | 1.1120× |
| copy | 95.014 | 72.832 | 72.786 | 1.3542× | 1.2612× | 1.0250× | 0.9814× |
