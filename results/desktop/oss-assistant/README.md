# SmolLM2 proposals for GPT-OSS 20B on CPU

This experiment uses a small model to suggest text for a much larger model with a different vocabulary. The [protocol](protocol.md) explains the byte bridge, acceptance rule, full-score checks and reproduction commands. Six short raw prompts test prose and Python continuations on three Linux CPU workers with AVX-512 VNNI. No GPU was timed.

The primary policy matched **47 of 63 offered IDs**. Replay reduced the number of post-prompt target calls from 410 to 363. Some calls now scored two columns. The extra column and assistant both cost CPU time.

## Integrated timing

After warm-up, direct time divided by assisted time after the first token was **0.959× and 1.008×**. For complete replies it was **0.968× and 1.008×**. A ratio below 1 means the assistant took longer. The two passes share one process. These are exploratory local measurements.

| Pass | Arm | First token s | Decode s | Total s | Decode IDs/s | Minor faults | Major faults |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | D | 3.656 | 34.025 | 37.681 | 12.05 | 0 | 0 |
| 1 | G | 3.443 | 35.478 | 38.920 | 11.56 | 0 | 0 |
| 2 | G | 3.261 | 33.844 | 37.105 | 12.11 | 1 | 3 |
| 2 | D | 3.299 | 34.107 | 37.406 | 12.02 | 0 | 0 |

Each row sums the selected requests in one pass. D generates directly. G includes all assistant decisions and grouped target checks. For each prompt D ran first in pass one, G first in pass two. Throughput counts only tokens after the first. The measured interval starts with pretokenized IDs and ends at generation completion. It excludes HTTP and JSON delivery.

| Prompt | D1 s | G1 s | Ratio 1 | D2 s | G2 s | Ratio 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| database | 5.553 | 4.996 | 1.112× | 5.261 | 4.157 | 1.266× |
| merge | 7.805 | 9.488 | 0.823× | 7.835 | 8.630 | 0.908× |
| bread | 5.799 | 5.655 | 1.025× | 5.576 | 4.815 | 1.158× |
| weather | 5.197 | 5.193 | 1.001× | 4.812 | 5.021 | 0.958× |
| parity | 5.433 | 5.249 | 1.035× | 5.835 | 5.509 | 1.059× |
| words | 4.238 | 4.897 | 0.865× | 4.788 | 5.711 | 0.838× |

Per-prompt times above cover decoding after the first token.

| Pass | Avoided ms | Group Δ ms | Singleton Δ ms | Draft ms | Other Δ ms | Net saved ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | +3869.6 | +2847.4 | +717.2 | +1757.3 | +0.2 | -1452.4 |
| 2 | +3714.8 | +3076.4 | -1292.6 | +1667.7 | +0.2 | +263.1 |

This accounting aligns calls at the same delivered token index. Avoided time is what direct decoding spent on the extra positions covered by hits. Group and singleton deltas are measured target times minus direct times at the corresponding anchor. Subtract those deltas, all draft time and the residual bookkeeping difference from avoided time to get net decode time saved. The terms include measurement noise and changing file residency.

Context and model initialization took 1.529 s for GPT-OSS and 0.056 s for SmolLM2. Total setup was 1.585 s. Shared process peak RSS reached 11796.8 MiB including warm-up. Both models remained mapped in both arms. This experiment does not isolate cold-start memory overhead.

## Live verification

Policy one-gap3 preserved all **416 delivered IDs**. The singleton and grouped branches agreed on 432 FP32 score vectors (86,870,016 values per branch), including rejected histories. The direct control matched every committed score vector. The runtime confirmed 63 grouped calls in execution order.

| Prompt | Delivered | Scored | Offered | Accepted | Discarded | Rollbacks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| database | 64 | 64 | 3 | 3 | 0 | 0 |
| merge | 96 | 105 | 15 | 6 | 9 | 9 |
| bread | 64 | 64 | 11 | 11 | 0 | 0 |
| weather | 64 | 64 | 13 | 13 | 0 | 0 |
| parity | 64 | 64 | 0 | 0 | 0 | 0 |
| words | 64 | 71 | 21 | 14 | 7 | 7 |

The child generated from prompt IDs and output length alone. Only a token selected from the target's own scores could enter the answer. A rejected guess and every later guess in the same group were removed from the target cache.

## Assistant screening

| Prompt | Set | Input | Output | Drafted | Bridged | Offered | Matched | Target calls | ID hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| database | dev | 32 | 64 | 24 | 24 | 3 | 3 | 60 | 994a95a6900e |
| merge | dev | 19 | 96 | 95 | 85 | 15 | 6 | 89 | 1fa7a0b8c22c |
| bread | prose | 17 | 64 | 63 | 63 | 11 | 11 | 52 | c1a60f01b988 |
| weather | prose | 10 | 64 | 63 | 62 | 13 | 13 | 50 | 44812522263a |
| parity | code | 19 | 64 | 4 | 4 | 0 | 0 | 63 | 0bd751956801 |
| words | code | 19 | 64 | 63 | 63 | 21 | 14 | 49 | ae5df013cc3e |

Drafted and bridged count the first prediction at every teacher-forced position, including positions the live policy would skip. Offered through target calls use the primary one-gap3 policy and advance past matched tokens. Output hashes cover all delivered IDs. The first output comes from the prompt.

Loading the assistant plus the target vocabulary took 0.467 s in this process. Peak RSS was 215.2 MiB. Across the six requests, recording up to three steps and exchanging the replies took 6.740 s.

The ASCII bridge stopped proposing early for database from ID 802 (39 positions) and parity from ID 50005 (59 positions). Those positions stay in the totals. A high acceptance rate on the remaining offers can coexist with low coverage.

The standalone HTTP control took 0.854 s to become ready. Across six requests, its own prediction timer recorded 42.537 s. These control timings include a first encounter with the weights. The separate live comparison uses warmed contexts and pretokenized IDs.

| Control | First ID s | Reply s | Server decode s | First draft ms |
| --- | ---: | ---: | ---: | ---: |
| database | 1.314 | 7.915 | 6.602 | 44.8 |
| merge | 0.887 | 11.396 | 10.510 | 33.7 |
| bread | 0.643 | 7.414 | 6.770 | 25.9 |
| weather | 0.449 | 7.228 | 6.778 | 17.6 |
| parity | 0.732 | 6.592 | 5.859 | 33.5 |
| words | 0.761 | 6.764 | 6.017 | 28.0 |

First draft includes assistant prefill through the first proposal decision. The independent control used no assistant. The two sets of times were collected in separate processes.

| Set | Policy | Steps | Hits / offers | Hit rate | Calls 1/2/3/4 | Draft ms | Calls ratio | Extra cost limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | one-gap3 | 158 | 9/18 | 50.0% | 131/18/0/0 | 1219.5 | 1.060× | -12.6% |
| dev | one-all | 158 | 25/84 | 29.8% | 49/84/0/0 | 1219.5 | 1.188× | 16.4% |
| dev | three-gap3 | 158 | 19/23 | 82.6% | 126/5/6/2 | 2891.4 | 1.137× | -33.5% |
| dev | three-all | 158 | 44/170 | 25.9% | 46/9/16/43 | 2891.4 | 1.386× | 10.2% |
| prose | one-gap3 | 126 | 24/24 | 100.0% | 78/24/0/0 | 888.1 | 1.235× | 65.6% |
| prose | one-all | 126 | 47/78 | 60.3% | 1/78/0/0 | 888.1 | 1.595× | 49.7% |
| prose | three-gap3 | 126 | 29/33 | 87.9% | 76/13/4/4 | 2421.5 | 1.299× | 19.6% |
| prose | three-all | 126 | 67/164 | 40.9% | 1/2/6/50 | 2421.5 | 2.136× | 27.1% |
| code | one-gap3 | 126 | 14/21 | 66.7% | 91/21/0/0 | 562.3 | 1.125× | 38.3% |
| code | one-all | 126 | 23/44 | 52.3% | 59/44/0/0 | 562.3 | 1.223× | 38.7% |
| code | three-gap3 | 126 | 23/27 | 85.2% | 88/7/4/4 | 1280.3 | 1.223× | 34.9% |
| code | three-all | 126 | 40/72 | 55.6% | 59/0/9/18 | 1280.3 | 1.465× | 36.7% |
| all | one-gap3 | 410 | 47/63 | 74.6% | 300/63/0/0 | 2669.9 | 1.129× | 33.8% |
| all | one-all | 410 | 95/206 | 46.1% | 109/206/0/0 | 2669.9 | 1.302× | 33.6% |
| all | three-gap3 | 410 | 71/83 | 85.5% | 290/25/14/10 | 6593.2 | 1.209× | 9.0% |
| all | three-all | 410 | 151/406 | 37.2% | 106/11/31/111 | 6593.2 | 1.583× | 21.5% |

The call ratio divides baseline singleton calls by simulated target calls. Different widths have different costs. The last column estimates how much extra work the target can afford per proposal, as a share of a singleton, before losing time. It uses the control server prediction time and a teacher-forced estimate of assistant work, including positions a live controller could skip. The [protocol](protocol.md) gives the formula. Neither column measures speedup.

## Evidence

| Raw file | SHA-256 |
| --- | ---: |
| [control.json](raw/control.json) | 0229828c82a2dcee1cc1b0423f98a2542a726f9c0b8d93180121f569a4fb473f |
| [screen.json](raw/screen.json) | 8b1a6a03afed3b4dd2ac4f145d675718811c4caa4b75a27f84cad43c0b510a45 |
| [proof.json](raw/proof.json) | cebab919bc9530065c29ef7b098e794af99c32fc01dd59f8167244d2414875e3 |
| [time.json](raw/time.json) | 47d8fb257a9a5f3d56f55cd0835f393a04497c73ba01fc5bccb48b758548d55a |

From the repository root, the saved results can be checked with Python 3.11 or newer without loading either model.

~~~sh
python3 -BS results/desktop/oss-assistant/test_protocol.py
python3 -BS results/desktop/oss-assistant/report.py --check
~~~
