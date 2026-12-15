# Short prompt padding on the mapped CPU server

[Protocol](README.md) · [Independent scores](../scores/README.md) · [Candidate](../release.patch.gz)

Each scored pair compares 32 generated token IDs and 4,861,952 FP32 values per arm. All recorded completions must match their own model and mode's server proof. Only complete 12-pair series enter the timing tables.

| Model | Mode | Server proof | Independent check | Pilot | Timings | English input |
| --- | ---: | --- | --- | --- | --- | ---: |
| qwen3-0.6b | 1 | [scores](raw/pad59-serve-scores-q8.json) | [pilot](../scores/raw/pad59-check-pilot-q8.json) | [pilot](raw/pad59-serve-pilot-q8.json) | [complete](raw/pad59-serve-complete-q8.json) | 28 |
| qwen2.5-1.5b-q4-0 | 3 | [scores](raw/pad59-serve-scores-q4.json) | [pilot](../scores/raw/pad59-check-pilot-q4.json) | [pilot](raw/pad59-serve-pilot-q4.json) | [complete](raw/pad59-serve-complete-q4.json) | 28 |
| qwen2.5-1.5b-q4-0 | 1 | [scores](raw/pad59-serve-scores-q4-1.json) | [pilot](../scores/raw/pad59-check-pilot-q4-1.json) | — | — | 28 |
| qwen2.5-1.5b-q4-0 | 2 | [scores](raw/pad59-serve-scores-q4-2.json) | [pilot](../scores/raw/pad59-check-pilot-q4-2.json) | — | — | 28 |

Off and on times are separate medians in milliseconds. Each ratio is the median of off time divided by on time within a pair. Above one favors padding. The two order columns each use six pairs. Active and control totals sum request intervals per launch before division. The English completion runs last and separately.

## qwen3-0.6b · mode 1

| Input | Interval | Off ms | On ms | Median ratio | On wins | Off first | On first |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All 28–31 | First token | 492.91 | 455.08 | 1.0690× | 8/12 | 1.0135× | 1.0956× |
| All 28–31 | Whole request | 732.49 | 716.12 | 1.0316× | 7/12 | 1.0070× | 1.0782× |
| All 28–31 | Prompt | 483.77 | 444.34 | 1.0657× | 8/12 | 1.0242× | 1.0905× |
| All 28–31 | After first | 247.97 | 251.82 | 0.9746× | 4/12 | 0.9450× | 0.9826× |
| 28 | First token | 118.82 | 114.79 | 0.9889× | 6/12 | 0.9228× | 1.1303× |
| 28 | Whole request | 184.57 | 184.37 | 1.0021× | 6/12 | 0.9388× | 1.0340× |
| 28 | Prompt | 116.00 | 113.50 | 0.9904× | 6/12 | 0.9215× | 1.1079× |
| 28 | After first | 62.35 | 66.60 | 0.9587× | 5/12 | 0.9587× | 1.0220× |
| 29 | First token | 109.93 | 112.29 | 1.0424× | 7/12 | 0.9703× | 1.0764× |
| 29 | Whole request | 175.08 | 174.19 | 0.9876× | 5/12 | 0.9572× | 1.0565× |
| 29 | Prompt | 108.65 | 111.29 | 1.0404× | 7/12 | 0.9702× | 1.0755× |
| 29 | After first | 61.76 | 62.54 | 0.9967× | 6/12 | 0.9393× | 1.1747× |
| 30 | First token | 126.76 | 114.96 | 1.0335× | 8/12 | 1.0921× | 0.9973× |
| 30 | Whole request | 184.75 | 177.11 | 1.0056× | 6/12 | 1.0323× | 0.9618× |
| 30 | Prompt | 125.35 | 113.28 | 1.0616× | 8/12 | 1.0971× | 1.0102× |
| 30 | After first | 61.28 | 64.97 | 0.9319× | 3/12 | 0.9306× | 0.9589× |
| 31 | First token | 124.63 | 115.79 | 1.1389× | 7/12 | 1.1510× | 1.0527× |
| 31 | Whole request | 186.04 | 173.25 | 1.0590× | 7/12 | 1.1163× | 1.0069× |
| 31 | Prompt | 123.49 | 111.88 | 1.1326× | 7/12 | 1.1947× | 1.0402× |
| 31 | After first | 61.30 | 62.39 | 1.0087× | 7/12 | 0.9061× | 1.0372× |
| 15 and 32 | First token | 198.32 | 186.30 | 1.1254× | 8/12 | 1.1214× | 1.1460× |
| 15 and 32 | Whole request | 330.56 | 318.63 | 1.0379× | 9/12 | 1.0062× | 1.1938× |
| 15 and 32 | Prompt | 189.05 | 183.80 | 1.0951× | 7/12 | 1.0340× | 1.1359× |
| 15 and 32 | After first | 134.14 | 127.35 | 1.0940× | 8/12 | 0.9196× | 1.1748× |
| 15 | First token | 66.28 | 75.58 | 0.9774× | 5/12 | 1.1612× | 0.9056× |
| 15 | Whole request | 133.56 | 140.40 | 1.0662× | 8/12 | 1.0196× | 1.1066× |
| 15 | Prompt | 63.79 | 73.00 | 0.9449× | 5/12 | 1.0787× | 0.8713× |
| 15 | After first | 64.08 | 66.32 | 1.0291× | 7/12 | 0.8635× | 1.3567× |
| 32 | First token | 125.02 | 112.15 | 1.0008× | 6/12 | 0.9466× | 1.2297× |
| 32 | Whole request | 186.76 | 175.02 | 1.0408× | 7/12 | 0.9924× | 1.1945× |
| 32 | Prompt | 123.70 | 110.84 | 0.9979× | 6/12 | 0.9444× | 1.2158× |
| 32 | After first | 66.30 | 60.22 | 1.1148× | 9/12 | 1.0943× | 1.1148× |
| English | First token | 122.87 | 102.28 | 1.1142× | 8/12 | 1.1142× | 1.0872× |
| English | Whole request | 188.15 | 167.10 | 1.0496× | 7/12 | 1.0496× | 1.0356× |
| English | Prompt | 121.37 | 101.23 | 1.0712× | 8/12 | 1.0712× | 1.0891× |
| English | After first | 61.65 | 64.82 | 0.9654× | 4/12 | 1.0190× | 0.8942× |

## qwen2.5-1.5b-q4-0 · mode 3

| Input | Interval | Off ms | On ms | Median ratio | On wins | Off first | On first |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All 28–31 | First token | 1331.25 | 1200.07 | 1.0797× | 7/12 | 1.0145× | 1.2708× |
| All 28–31 | Whole request | 1926.04 | 1669.27 | 1.0971× | 8/12 | 1.0362× | 1.3095× |
| All 28–31 | Prompt | 1325.81 | 1172.73 | 1.0758× | 8/12 | 1.0001× | 1.2719× |
| All 28–31 | After first | 471.79 | 462.20 | 1.0265× | 7/12 | 0.9617× | 1.1151× |
| 28 | First token | 318.48 | 275.67 | 1.1090× | 8/12 | 1.0503× | 1.1090× |
| 28 | Whole request | 448.99 | 392.16 | 1.1180× | 9/12 | 1.1366× | 1.1180× |
| 28 | Prompt | 317.05 | 274.39 | 1.1090× | 8/12 | 1.0419× | 1.1090× |
| 28 | After first | 119.58 | 112.76 | 1.1370× | 9/12 | 1.1028× | 1.1559× |
| 29 | First token | 321.47 | 299.96 | 1.0560× | 7/12 | 0.9992× | 1.1055× |
| 29 | Whole request | 444.87 | 425.22 | 0.9985× | 6/12 | 0.9289× | 1.2403× |
| 29 | Prompt | 315.34 | 286.41 | 1.1107× | 7/12 | 1.0354× | 1.1398× |
| 29 | After first | 112.01 | 126.52 | 0.8773× | 4/12 | 0.8484× | 0.9688× |
| 30 | First token | 320.68 | 282.38 | 1.0656× | 7/12 | 0.9510× | 1.4474× |
| 30 | Whole request | 430.45 | 393.88 | 1.0171× | 8/12 | 0.9637× | 1.3223× |
| 30 | Prompt | 318.76 | 279.05 | 1.0780× | 7/12 | 0.9228× | 1.4497× |
| 30 | After first | 111.18 | 112.78 | 0.9298× | 4/12 | 0.8991× | 0.9980× |
| 31 | First token | 341.18 | 278.64 | 1.2663× | 8/12 | 1.0148× | 1.3298× |
| 31 | Whole request | 456.75 | 376.73 | 1.2092× | 9/12 | 1.0137× | 1.2398× |
| 31 | Prompt | 338.86 | 277.17 | 1.2626× | 8/12 | 1.0531× | 1.3363× |
| 31 | After first | 111.33 | 106.20 | 1.0283× | 8/12 | 1.0196× | 1.0768× |
| 15 and 32 | First token | 486.99 | 482.83 | 0.9445× | 4/12 | 0.9292× | 1.0068× |
| 15 and 32 | Whole request | 721.78 | 706.06 | 0.9602× | 4/12 | 0.9420× | 0.9935× |
| 15 and 32 | Prompt | 475.66 | 477.96 | 0.9359× | 4/12 | 0.9359× | 1.0115× |
| 15 and 32 | After first | 231.93 | 236.22 | 0.9705× | 5/12 | 0.9283× | 1.0053× |
| 15 | First token | 187.03 | 166.76 | 1.1060× | 8/12 | 1.0314× | 1.1743× |
| 15 | Whole request | 306.86 | 280.10 | 1.0730× | 7/12 | 0.9924× | 1.1001× |
| 15 | Prompt | 185.71 | 164.10 | 1.1226× | 8/12 | 1.0316× | 1.2120× |
| 15 | After first | 115.98 | 119.20 | 0.9937× | 6/12 | 0.9280× | 1.0000× |
| 32 | First token | 307.61 | 317.50 | 0.9791× | 5/12 | 0.9386× | 0.9791× |
| 32 | Whole request | 421.42 | 430.48 | 0.9828× | 5/12 | 0.9634× | 0.9911× |
| 32 | Prompt | 302.90 | 305.75 | 0.9625× | 6/12 | 0.9394× | 0.9652× |
| 32 | After first | 114.26 | 114.11 | 0.9923× | 5/12 | 0.9845× | 0.9994× |
| English | First token | 306.19 | 280.12 | 1.0562× | 7/12 | 0.9788× | 1.1322× |
| English | Whole request | 423.06 | 403.73 | 0.9832× | 6/12 | 0.9704× | 0.9971× |
| English | Prompt | 298.98 | 277.35 | 1.0655× | 7/12 | 0.9731× | 1.1276× |
| English | After first | 113.76 | 115.68 | 0.9531× | 5/12 | 0.9653× | 0.9503× |
