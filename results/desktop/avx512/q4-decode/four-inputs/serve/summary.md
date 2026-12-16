# Four simultaneous Qwen2.5 1.5B requests

[Method and criteria](README.md) · [Comparisons](captures.json) · [Native checks](native.log) · [Build](build.json)

Each CPU path compares the same four active slots with plain kernels (A) and tuned kernels (B). Rates divide 256 generated tokens by the median time from simultaneous release through the last stream closing. The speed ratios are medians of eight paired A/B durations. Values above one favor B. Eligibility applies only to a separate command-line trial.

| CPU path | A tokens/s | B tokens/s | All complete | Generation | Eligible |
| --- | ---: | ---: | ---: | ---: | --- |
| AVX-512 VNNI | 34.76 | 36.59 | 1.0586× | 1.1088× | Yes |
| AVX2 | 24.34 | 31.55 | 1.3460× | 1.4270× | Yes |
| 256-bit VNNI | 33.46 | 40.74 | 1.2100× | 1.2823× | Yes |

## Score checks

Within each CPU path, both concurrent settings matched the serial prompt IDs, output IDs, text, stop reasons and all FP32 vocabulary score digests. Each setting processed 307 prompt tokens and generated 256 tokens across four requests.

Calls include four prompts. The four width columns count decode calls after those prompts. The minimum for width four comes from total calls alone. A marker shows first use of the selected kernel somewhere in a run. It cannot count matrix products.

| CPU path | Log | Setting | Calls | Width 1 | Width 2 | Width 3 | Width 4 | Min 4 | FP32 scores | Marker |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [AVX-512 VNNI](raw/quad233-check.json.gz) | [Log](raw/quad233-check.log.gz) | solo | 256 | 252 | 0 | 0 | 0 | 0 | 38,895,616 | 0 |
| [AVX-512 VNNI](raw/quad233-check.json.gz) | [Log](raw/quad233-check.log.gz) | plain | 68 | 1 | 0 | 1 | 62 | 60 | 38,895,616 | 0 |
| [AVX-512 VNNI](raw/quad233-check.json.gz) | [Log](raw/quad233-check.log.gz) | tuned | 68 | 1 | 0 | 1 | 62 | 60 | 38,895,616 | 1 |
| [AVX2](raw/quad233-avx2.json.gz) | [Log](raw/quad233-avx2.log.gz) | solo | 256 | 252 | 0 | 0 | 0 | 0 | 38,895,616 | 0 |
| [AVX2](raw/quad233-avx2.json.gz) | [Log](raw/quad233-avx2.log.gz) | plain | 69 | 2 | 1 | 0 | 62 | 57 | 38,895,616 | 0 |
| [AVX2](raw/quad233-avx2.json.gz) | [Log](raw/quad233-avx2.log.gz) | tuned | 68 | 1 | 0 | 1 | 62 | 60 | 38,895,616 | 1 |
| [256-bit VNNI](raw/quad233-vl.json.gz) | [Log](raw/quad233-vl.log.gz) | solo | 256 | 252 | 0 | 0 | 0 | 0 | 38,895,616 | 0 |
| [256-bit VNNI](raw/quad233-vl.json.gz) | [Log](raw/quad233-vl.log.gz) | plain | 68 | 1 | 0 | 1 | 62 | 60 | 38,895,616 | 0 |
| [256-bit VNNI](raw/quad233-vl.json.gz) | [Log](raw/quad233-vl.log.gz) | tuned | 69 | 2 | 1 | 0 | 62 | 57 | 38,895,616 | 1 |

The serial traces also allow a comparison across CPU settings. Each concurrent run must match its own serial reference. Cross-setting agreement is optional.

| Serial control | IDs, text and stops vs AVX-512 | All score digests vs AVX-512 |
| --- | --- | --- |
| AVX2 | Match | Match |
| 256-bit VNNI | Match | Match |

## AVX-512 VNNI with three workers

[Raw timings](raw/quad233-time.json.gz) · [Log](raw/quad233-time.log.gz)

Both settings reproduced this CPU path’s answers in every round. The table excludes warm-up. The minimum number of four-input calls is a lower bound for each round.

| Setting | Combined tokens/s | Minimum four-input calls by round |
| --- | ---: | --- |
| plain | 34.76 | 60, 60, 57, 57, 54, 60, 57, 57 |
| tuned | 36.59 | 60, 63, 54, 57, 57, 60, 60, 57 |

A and B are median durations. AB and BA split paired ratios by order. Overall divides the sum of A times by the sum of B times. Generation starts when all four clients have seen a token and ends when the last token arrives.

| Interval | A ms | B ms | Paired | B wins | AB | BA | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All complete | 7,364.88 | 6,996.02 | 1.0586× | 6/8 | 1.1447× | 1.0273× | 1.0560× |
| All first tokens | 2,093.07 | 2,201.32 | 1.0165× | 5/8 | 1.0647× | 0.9310× | 0.9985× |
| Latest first to latest last | 5,169.50 | 4,835.41 | 1.1088× | 6/8 | 1.1834× | 1.0424× | 1.0818× |
| Cache | 7,311.68 | 6,945.64 | 1.0567× | 7/8 | 1.1367× | 1.0263× | 1.0541× |
| Newsletter | 7,362.52 | 6,995.23 | 1.0529× | 6/8 | 1.1458× | 1.0183× | 1.0544× |
| Count | 7,283.68 | 6,975.67 | 1.0529× | 7/8 | 1.1378× | 1.0259× | 1.0521× |
| Plan | 7,312.96 | 6,936.94 | 1.0600× | 7/8 | 1.1418× | 1.0308× | 1.0584× |

### Duration ratios by round

| Interval | 1 AB | 2 BA | 3 BA | 4 AB | 5 AB | 6 BA | 7 BA | 8 AB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All complete | 1.0262× | 0.8471× | 0.9961× | 1.2108× | 1.0787× | 1.0586× | 1.0586× | 1.2163× |
| Latest first to latest last | 1.0271× | 0.8392× | 0.9776× | 1.2564× | 1.1104× | 1.1073× | 1.1231× | 1.2700× |

## AVX2 with three workers

[Raw timings](raw/quad233-a2time.json.gz) · [Log](raw/quad233-a2time.log.gz)

Both settings reproduced this CPU path’s answers in every round. The table excludes warm-up. The minimum number of four-input calls is a lower bound for each round.

| Setting | Combined tokens/s | Minimum four-input calls by round |
| --- | ---: | --- |
| plain | 24.34 | 57, 57, 57, 63, 57, 57, 54, 60 |
| tuned | 31.55 | 60, 60, 60, 60, 60, 60, 60, 63 |

A and B are median durations. AB and BA split paired ratios by order. Overall divides the sum of A times by the sum of B times. Generation starts when all four clients have seen a token and ends when the last token arrives.

| Interval | A ms | B ms | Paired | B wins | AB | BA | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All complete | 10,515.52 | 8,114.91 | 1.3460× | 8/8 | 1.3806× | 1.2499× | 1.2830× |
| All first tokens | 2,584.84 | 2,470.63 | 1.0629× | 7/8 | 1.1124× | 1.0301× | 1.0844× |
| Latest first to latest last | 7,857.83 | 5,803.49 | 1.4270× | 8/8 | 1.4891× | 1.3051× | 1.3640× |
| Cache | 10,452.01 | 8,073.74 | 1.3353× | 8/8 | 1.3696× | 1.2496× | 1.2781× |
| Newsletter | 10,440.04 | 8,114.50 | 1.3414× | 8/8 | 1.3688× | 1.2458× | 1.2778× |
| Count | 10,468.10 | 8,114.42 | 1.3364× | 8/8 | 1.3710× | 1.2430× | 1.2788× |
| Plan | 10,515.33 | 8,076.66 | 1.3546× | 8/8 | 1.3862× | 1.2528× | 1.2904× |

### Duration ratios by round

| Interval | 1 AB | 2 BA | 3 BA | 4 AB | 5 AB | 6 BA | 7 BA | 8 AB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All complete | 1.3696× | 1.1773× | 1.1259× | 1.1399× | 1.3933× | 1.3224× | 1.3910× | 1.3916× |
| Latest first to latest last | 1.4877× | 1.2439× | 1.1811× | 1.1868× | 1.4904× | 1.3663× | 1.5180× | 1.5030× |

## 256-bit VNNI with three workers

[Raw timings](raw/quad233-vltime.json.gz) · [Log](raw/quad233-vltime.log.gz)

Both settings reproduced this CPU path’s answers in every round. The table excludes warm-up. The minimum number of four-input calls is a lower bound for each round.

| Setting | Combined tokens/s | Minimum four-input calls by round |
| --- | ---: | --- |
| plain | 33.46 | 60, 60, 57, 60, 60, 54, 63, 57 |
| tuned | 40.74 | 60, 60, 60, 60, 60, 57, 57, 60 |

A and B are median durations. AB and BA split paired ratios by order. Overall divides the sum of A times by the sum of B times. Generation starts when all four clients have seen a token and ends when the last token arrives.

| Interval | A ms | B ms | Paired | B wins | AB | BA | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All complete | 7,651.99 | 6,283.10 | 1.2100× | 8/8 | 1.1699× | 1.2283× | 1.2243× |
| All first tokens | 1,968.80 | 1,904.51 | 0.9927× | 3/8 | 1.0450× | 0.9271× | 1.0349× |
| Latest first to latest last | 5,552.43 | 4,332.50 | 1.2823× | 8/8 | 1.2263× | 1.3425× | 1.3102× |
| Cache | 7,608.94 | 6,250.79 | 1.2013× | 8/8 | 1.1671× | 1.2320× | 1.2230× |
| Newsletter | 7,651.55 | 6,282.50 | 1.2193× | 8/8 | 1.1664× | 1.2421× | 1.2257× |
| Count | 7,651.73 | 6,282.88 | 1.2039× | 8/8 | 1.1674× | 1.2222× | 1.2228× |
| Plan | 7,651.76 | 6,250.52 | 1.2170× | 8/8 | 1.1799× | 1.2291× | 1.2256× |

### Duration ratios by round

| Interval | 1 AB | 2 BA | 3 BA | 4 AB | 5 AB | 6 BA | 7 BA | 8 AB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All complete | 1.2023× | 1.2635× | 1.1293× | 1.1000× | 1.5727× | 1.2178× | 1.2388× | 1.1376× |
| Latest first to latest last | 1.2534× | 1.4252× | 1.2274× | 1.1473× | 1.6093× | 1.3738× | 1.3112× | 1.1992× |
