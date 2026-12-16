# Qwen3 4B with one draft token

[Method and decision rule](README.md) · [All comparisons](captures.json) · [Server build](../../avx512/q4-decode/two/streams/serve/build.json) · [Draft conversion](conversion.json)

A generates directly. B adds four-row singleton products. C keeps B and adds a Qwen3 0.6B draft. D also uses the split two-input product when the target verifies a proposal.

**D met the timing rule against both direct settings.** Across the three requests, the median paired first-to-last ratio for D was 1.3171× against A and 1.2438× against B. Changing only the two-input kernel from C to D gave 1.0537×. This incremental change met the same rule. Ratios above one favor D.

## Target verification

Within each CPU mode, every setting reproduced the direct prompt IDs, delivered IDs, text, stops and every committed score digest. The two draft settings also made the same decisions. Counts include the warm-up and reset, so each row covers 156 committed tokens. Unused target rows are excluded from the FP32 comparison.

| CPU | Log | Setting | Target calls | Accepted / offered | Unused rows | FP32 scores checked |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [AVX-512 VNNI](raw/cap231-check.json.gz) | [Log](raw/cap231-check.log.gz) | A | 156 | — | 0 | 23,702,016 |
| [AVX-512 VNNI](raw/cap231-check.json.gz) | [Log](raw/cap231-check.log.gz) | B | 156 | — | 0 | 23,702,016 |
| [AVX-512 VNNI](raw/cap231-check.json.gz) | [Log](raw/cap231-check.log.gz) | C | 92 | 64 / 82 | 18 | 23,702,016 |
| [AVX-512 VNNI](raw/cap231-check.json.gz) | [Log](raw/cap231-check.log.gz) | D | 92 | 64 / 82 | 18 | 23,702,016 |
| [AVX2](raw/cap231-avx2.json.gz) | [Log](raw/cap231-avx2.log.gz) | A | 156 | — | 0 | 23,702,016 |
| [AVX2](raw/cap231-avx2.json.gz) | [Log](raw/cap231-avx2.log.gz) | B | 156 | — | 0 | 23,702,016 |
| [AVX2](raw/cap231-avx2.json.gz) | [Log](raw/cap231-avx2.log.gz) | C | 92 | 64 / 82 | 18 | 23,702,016 |
| [AVX2](raw/cap231-avx2.json.gz) | [Log](raw/cap231-avx2.log.gz) | D | 92 | 64 / 82 | 18 | 23,702,016 |

Across CPU modes, answers matched, score digests matched and proposal decisions matched. Only within-mode equality was required.

## Eight AVX-512 VNNI rounds

[Original timings](raw/cap231-time.json.gz) · [Log](raw/cap231-time.log.gz)

Each round used one process at a time. The numbers below exclude startup, warm-up and reset. Each setting delivered the same 144 tokens across three requests. First-token, first-to-last and complete times are medians of the three summed intervals in each round. Complete time includes prompt processing and stream closure.

| Setting | First tokens, ms | First to last, ms | Complete, ms | Decode ms/token | Complete ms/token | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 2,127.81 | 14,521.96 | 16,663.34 | 102.993 | 115.718 | 9.71 |
| B | 2,154.04 | 13,273.27 | 15,413.98 | 94.137 | 107.042 | 10.62 |
| C | 2,432.41 | 11,779.88 | 13,989.71 | 83.545 | 97.151 | 11.97 |
| D | 2,342.14 | 10,684.68 | 13,072.62 | 75.778 | 90.782 | 13.20 |

First-to-last rates use the 141 tokens following the first tokens. Complete rates use all 144. Timing retained token IDs and proposal decisions and omitted score logging.

### Paired comparisons

Each cell compares times within a round before taking a median. Left/right gives the ratio of durations. Wins count strict improvements for the right setting. The order columns split eight rounds into groups of four. Overall divides summed durations. The screen combines all criteria in the method.

| Left/right | First token | Complete | First to last | Wins | Left first | Right first | Overall | Lowest task | Screen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A/B | 0.9744× | 1.0741× | 1.0906× | 8/8 | 1.0341× | 1.1228× | 1.0974× | 1.0923× | Pass |
| A/C | 0.8962× | 1.1295× | 1.1739× | 8/8 | 1.1739× | 1.1787× | 1.1896× | 1.0368× | Pass |
| A/D | 0.8817× | 1.2378× | 1.3171× | 8/8 | 1.2343× | 1.3989× | 1.3269× | 1.1404× | Pass |
| B/C | 0.9191× | 1.0703× | 1.1131× | 6/8 | 1.0627× | 1.1131× | 1.0841× | 0.9638× | Miss |
| B/D | 0.9450× | 1.1880× | 1.2438× | 7/8 | 1.1970× | 1.2917× | 1.2091× | 1.0521× | Pass |
| C/D | 1.0394× | 1.0522× | 1.0537× | 8/8 | 1.0863× | 1.0414× | 1.1154× | 1.0548× | Pass |

Wins, order, overall and the lowest task ratio use first-to-last durations.

### Cost per confirmed token

Each one-token proposal confirms one output after a rejection or two after acceptance. The window cost sums draft and verification timers before dividing by confirmed outputs. These internal measurements exclude initial prompt processing and any final unpaired step. The client’s first-to-last measurement includes that step. Column medians may come from different rounds.

| Task | Setting | Accepted / offered | Tokens/window | Draft ms/window | Verify ms/window | Window ms/token | Unpaired | Decode ms/token |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | C | 16 / 30 | 1.533 | 16.742 | 131.187 | 96.499 | 1 | 96.704 |
| prose | D | 16 / 30 | 1.533 | 16.637 | 121.189 | 89.872 | 1 | 90.264 |
| code | C | 23 / 23 | 2.000 | 16.531 | 138.036 | 77.256 | 1 | 77.498 |
| code | D | 23 / 23 | 2.000 | 15.569 | 116.904 | 66.255 | 1 | 67.339 |
| copy | C | 23 / 23 | 2.000 | 17.766 | 138.376 | 77.894 | 1 | 78.506 |
| copy | D | 23 / 23 | 2.000 | 16.218 | 119.635 | 67.927 | 1 | 68.650 |
| total | C | 62 / 76 | 1.816 | 16.860 | 133.948 | 83.053 | 3 | 83.545 |
| total | D | 62 / 76 | 1.816 | 16.326 | 120.445 | 75.323 | 3 | 75.778 |

### Individual requests

Each prompt requested 48 tokens. Decode costs use 47 continuation tokens. B/D includes the draft. C/D isolates the split kernel.

| Task | A ms/token | B ms/token | C ms/token | D ms/token | B/D decode | B/D complete | C/D decode | C/D complete |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | 103.381 | 94.618 | 96.704 | 90.264 | 1.0521× | 1.0518× | 1.0548× | 1.0749× |
| code | 108.128 | 95.688 | 77.498 | 67.339 | 1.4127× | 1.3375× | 1.1102× | 1.0852× |
| copy | 99.437 | 88.570 | 78.506 | 68.650 | 1.3212× | 1.2175× | 1.0931× | 1.0670× |
