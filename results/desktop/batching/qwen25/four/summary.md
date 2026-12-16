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

### Four-slot recommendation

The [rule](README.md#recommendation-rule) uses both queues and exact nanosecond ratios. It tests the time to complete a queue on this machine. Check the first-answer times below for interactive use.

| CPU path | Meets rule | Missed conditions |
| --- | --- | --- |
| AVX-512 VNNI | No | balanced C/D ≥ 1.03, at least five wins vs C, pooled C/D > 1, C/D > 1 with C first |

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
