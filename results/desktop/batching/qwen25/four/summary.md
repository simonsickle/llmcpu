# Qwen2.5 1.5B with one, two or four CPU slots

[Method and examples](README.md) · [Measurements](captures.json) · [Workloads](cases.py) · [Build](build.json) · [Native checks](native.log)

A runs one slot, B runs two tuned slots, C runs four ordinary slots and D runs four tuned slots. Each uses the same mapped weights, three workers and 256 positions per slot.

## Complete command

Times are medians in milliseconds from launching Python until process exit. They include server startup, prompt processing, ordered output and shutdown. Throughput divides generated tokens, including end tokens, by D’s median duration in seconds.

The ratios divide times within each round before taking a median across eight rounds. Values above one favor D. B/D compares tuned two-slot and four-slot commands. C/D isolates tuning at four slots.

| CPU path | Queue | A ms | B ms | C ms | D ms | D tokens/s | A/D | B/D | C/D | D wins vs C |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [AVX-512 VNNI](raw/multi249-time.json.gz) | balanced | 12,470.51 | 7,506.53 | 6,035.75 | 6,015.04 | 42.56 | 2.0676× | 1.2870× | 0.9931× | 4/8 |
| [AVX-512 VNNI](raw/multi249-time.json.gz) | mixed | 4,289.71 | 3,844.65 | 3,755.19 | 3,650.63 | 13.15 | 1.1588× | 1.0982× | 0.9757× | 3/8 |
| [AVX2](raw/multi249-a2time.json.gz) | balanced | 12,239.59 | 9,296.72 | 9,668.70 | 7,452.91 | 34.35 | 1.5917× | 1.2355× | 1.1830× | 8/8 |
| [AVX2](raw/multi249-a2time.json.gz) | mixed | 4,807.14 | 4,717.89 | 4,409.89 | 4,156.84 | 11.55 | 1.1669× | 1.1756× | 1.0676× | 6/8 |
| [256-bit VNNI](raw/multi249-vltime.json.gz) | balanced | 11,586.34 | 8,802.08 | 7,679.38 | 6,626.34 | 38.63 | 1.8315× | 1.3265× | 1.2749× | 7/8 |
| [256-bit VNNI](raw/multi249-vltime.json.gz) | mixed | 4,066.11 | 3,835.51 | 3,712.76 | 3,599.88 | 13.33 | 1.1248× | 1.0691× | 1.0380× | 5/8 |

### Four-slot recommendation

The [rule](README.md#recommendation-rule) uses both queues and exact nanosecond ratios. It tests the time to complete a queue on this machine. Check the first-answer times below for interactive use.

| CPU path | Meets rule | Missed conditions |
| --- | --- | --- |
| AVX-512 VNNI | No | balanced C/D ≥ 1.03, at least five wins vs C, pooled C/D > 1, C/D > 1 with C first |
| AVX2 | Yes | — |
| 256-bit VNNI | Yes | — |

## Agreement with one slot

Within each CPU setting, B, C and D matched A on prompt IDs, generated IDs, text, stop reasons and every pre-sampling vocabulary score digest. Each FP32 count covers one setting. The last three columns count generation calls with both inputs in B or all four inputs in C and D. They exclude the initial prompts.

| CPU path | Log | Queue | Requests | Input tokens | Outputs | EOS | FP32 scores | B width 2 | C width 4 | D width 4 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [AVX-512 VNNI](raw/multi249-check.json.gz) | [Log](raw/multi249-check.log.gz) | balanced | 4 | 307 | 256 | 0 | 38,895,616 | 124 | 62 | 62 |
| [AVX-512 VNNI](raw/multi249-check.json.gz) | [Log](raw/multi249-check.log.gz) | mixed | 8 | 323 | 48 | 4 | 7,292,928 | 11 | 4 | 4 |
| [AVX2](raw/multi249-avx2.json.gz) | [Log](raw/multi249-avx2.log.gz) | balanced | 4 | 307 | 256 | 0 | 38,895,616 | 124 | 62 | 62 |
| [AVX2](raw/multi249-avx2.json.gz) | [Log](raw/multi249-avx2.log.gz) | mixed | 8 | 323 | 48 | 4 | 7,292,928 | 11 | 3 | 3 |
| [256-bit VNNI](raw/multi249-vl.json.gz) | [Log](raw/multi249-vl.log.gz) | balanced | 4 | 307 | 256 | 0 | 38,895,616 | 124 | 62 | 62 |
| [256-bit VNNI](raw/multi249-vl.json.gz) | [Log](raw/multi249-vl.log.gz) | mixed | 8 | 323 | 48 | 4 | 7,292,928 | 11 | 4 | 4 |

The balanced reference comes from the [fixed-length server run](../../../avx512/q4-decode/four-inputs/serve/summary.md). The mixed reference uses [the earlier command](../two/summary.md). The current commands allow natural stops in both queues.

The one-slot controls also matched the earlier IDs, text, stops and score digests.

## AVX-512 VNNI timing details

[Original runs](raw/multi249-time.json.gz) · [Log](raw/multi249-time.log.gz)

Each timed command returned the matching serial output bytes. First and final answers are complete JSON lines in input order. Ratios compare the two tuned commands (B/D) and the two four-slot commands (C/D). Order columns split C/D into four rounds each. Overall divides the sums of C and D durations.

| Queue | Interval | A ms | B ms | C ms | D ms | B/D | C/D | D wins vs C | C first | D first | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced | First answer | 3,229.74 | 4,210.86 | 5,888.80 | 5,863.42 | 0.7183× | 0.9982× | 4/8 | 0.9638× | 1.0220× | 0.9843× |
| balanced | Final answer | 12,316.29 | 7,393.43 | 5,927.73 | 5,919.00 | 1.2966× | 0.9931× | 4/8 | 0.9589× | 1.0098× | 0.9801× |
| balanced | Process exit | 12,470.51 | 7,506.53 | 6,035.75 | 6,015.04 | 1.2870× | 0.9931× | 4/8 | 0.9592× | 1.0097× | 0.9799× |
| mixed | First answer | 692.65 | 725.79 | 1,174.47 | 671.73 | 1.0863× | 1.5366× | 5/8 | 1.7227× | 1.1972× | 1.3103× |
| mixed | Final answer | 4,157.38 | 3,756.43 | 3,674.26 | 3,544.40 | 1.0995× | 0.9747× | 3/8 | 1.0276× | 0.9617× | 1.0000× |
| mixed | Process exit | 4,289.71 | 3,844.65 | 3,755.19 | 3,650.63 | 1.0982× | 0.9757× | 3/8 | 1.0270× | 0.9641× | 1.0051× |

| Process exit C/D | 1 ABDC | 2 BCAD | 3 CDBA | 4 DACB | 5 DACB | 6 CDBA | 7 BCAD | 8 ABDC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced | 1.0572× | 0.9129× | 1.0054× | 1.0387× | 0.9808× | 1.1087× | 0.8117× | 0.9752× |
| mixed | 1.0253× | 0.9515× | 1.0788× | 0.9505× | 0.9519× | 0.9752× | 1.1486× | 0.9763× |

D reported grouped Q4_K use in 8/8 balanced and 8/8 mixed commands. B reported it in all runs. The status covers an entire command. Only the diagnostic traces count individual grouped calls.

## AVX2 timing details

[Original runs](raw/multi249-a2time.json.gz) · [Log](raw/multi249-a2time.log.gz)

Each timed command returned the matching serial output bytes. First and final answers are complete JSON lines in input order. Ratios compare the two tuned commands (B/D) and the two four-slot commands (C/D). Order columns split C/D into four rounds each. Overall divides the sums of C and D durations.

| Queue | Interval | A ms | B ms | C ms | D ms | B/D | C/D | D wins vs C | C first | D first | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced | First answer | 3,126.69 | 5,199.32 | 9,504.86 | 7,314.82 | 0.6991× | 1.1882× | 8/8 | 1.2659× | 1.1882× | 1.2287× |
| balanced | Final answer | 12,134.54 | 9,190.97 | 9,575.56 | 7,348.17 | 1.2351× | 1.1889× | 8/8 | 1.2668× | 1.1889× | 1.2294× |
| balanced | Process exit | 12,239.59 | 9,296.72 | 9,668.70 | 7,452.91 | 1.2355× | 1.1830× | 8/8 | 1.2678× | 1.1830× | 1.2283× |
| mixed | First answer | 664.96 | 713.87 | 1,432.73 | 1,177.30 | 0.7157× | 0.8707× | 3/8 | 0.7429× | 1.3060× | 0.9996× |
| mixed | Final answer | 4,726.16 | 4,636.18 | 4,304.57 | 4,079.26 | 1.1781× | 1.0685× | 6/8 | 1.0248× | 1.0953× | 1.0494× |
| mixed | Process exit | 4,807.14 | 4,717.89 | 4,409.89 | 4,156.84 | 1.1756× | 1.0676× | 6/8 | 1.0295× | 1.0942× | 1.0518× |

| Process exit C/D | 1 ABDC | 2 BCAD | 3 CDBA | 4 DACB | 5 DACB | 6 CDBA | 7 BCAD | 8 ABDC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced | 1.2549× | 1.3620× | 1.1364× | 1.1822× | 1.1838× | 1.1736× | 1.4215× | 1.1363× |
| mixed | 1.1625× | 1.1096× | 0.9772× | 1.1351× | 1.0489× | 1.0818× | 0.8886× | 1.0533× |

D reported grouped Q4_K use in 8/8 balanced and 8/8 mixed commands. B reported it in all runs. The status covers an entire command. Only the diagnostic traces count individual grouped calls.

## 256-bit VNNI timing details

[Original runs](raw/multi249-vltime.json.gz) · [Log](raw/multi249-vltime.log.gz)

Each timed command returned the matching serial output bytes. First and final answers are complete JSON lines in input order. Ratios compare the two tuned commands (B/D) and the two four-slot commands (C/D). Order columns split C/D into four rounds each. Overall divides the sums of C and D durations.

| Queue | Interval | A ms | B ms | C ms | D ms | B/D | C/D | D wins vs C | C first | D first | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced | First answer | 3,188.15 | 4,946.11 | 7,499.73 | 6,456.14 | 0.7513× | 1.2707× | 7/8 | 1.2695× | 1.2707× | 1.2074× |
| balanced | Final answer | 11,482.10 | 8,722.80 | 7,556.17 | 6,519.89 | 1.3300× | 1.2736× | 7/8 | 1.2659× | 1.2736× | 1.2081× |
| balanced | Process exit | 11,586.34 | 8,802.08 | 7,679.38 | 6,626.34 | 1.3265× | 1.2749× | 7/8 | 1.2593× | 1.2773× | 1.2061× |
| mixed | First answer | 579.21 | 960.20 | 1,565.20 | 1,524.65 | 0.6191× | 1.1205× | 5/8 | 1.0333× | 1.1205× | 1.0718× |
| mixed | Final answer | 3,985.02 | 3,758.69 | 3,617.09 | 3,518.11 | 1.0615× | 1.0401× | 5/8 | 0.9932× | 1.1032× | 1.0337× |
| mixed | Process exit | 4,066.11 | 3,835.51 | 3,712.76 | 3,599.88 | 1.0691× | 1.0380× | 5/8 | 0.9927× | 1.1001× | 1.0346× |

| Process exit C/D | 1 ABDC | 2 BCAD | 3 CDBA | 4 DACB | 5 DACB | 6 CDBA | 7 BCAD | 8 ABDC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced | 1.2742× | 1.2755× | 1.2430× | 0.9579× | 1.2995× | 1.0307× | 1.3699× | 1.2805× |
| mixed | 0.9945× | 0.8315× | 1.0587× | 1.2668× | 1.1573× | 1.0331× | 0.9522× | 1.0429× |

D reported grouped Q4_K use in 8/8 balanced and 8/8 mixed commands. B reported it in all runs. The status covers an entire command. Only the diagnostic traces count individual grouped calls.
