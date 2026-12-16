# Qwen2.5 1.5B command times with two CPU slots

[Method and example](README.md) · [All measurements](captures.json) · [Workloads](cases.py) · [Build](build.json) · [Native checks](native.log)

A is one slot. B is the existing two-slot command. C adds `--tuned-ops` to B. All commands use three workers, mapped weights and 256 positions per slot.

## Complete command

Times are medians in milliseconds from launching Python through process exit. The clock includes model startup, both prompts or the full mixed queue, writing the answers and shutdown. The rate divides the queue’s generated tokens, including EOS, by C’s median time. It measures the whole queue.

Each ratio divides the left duration by the right duration within a round, then takes the median across six rounds. Above one favors the right setting. The last column isolates the effect of tuning with two slots.

| CPU path | Queue | A ms | B ms | C ms | C tokens/s | A/B | A/C | B/C | C wins vs B |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [AVX-512 VNNI](raw/serve230-time.json.gz) | balanced | 6,729.83 | 5,188.55 | 4,598.77 | 27.83 | 1.3004× | 1.4655× | 1.0878× | 5/6 |
| [AVX-512 VNNI](raw/serve230-time.json.gz) | mixed | 4,242.62 | 4,049.39 | 3,995.92 | 12.01 | 1.0478× | 1.0965× | 1.0166× | 4/6 |
| [AVX2](raw/serve230-a2time.json.gz) | balanced | 7,138.73 | 6,061.77 | 5,467.09 | 23.41 | 1.2075× | 1.2589× | 1.1016× | 4/6 |
| [AVX2](raw/serve230-a2time.json.gz) | mixed | 4,811.87 | 4,595.05 | 4,550.59 | 10.55 | 1.0765× | 1.0776× | 1.0185× | 3/6 |
| [256-bit VNNI](raw/serve230-vltime.json.gz) | balanced | 6,640.88 | 5,782.32 | 5,052.53 | 25.33 | 1.2098× | 1.3267× | 1.1681× | 6/6 |
| [256-bit VNNI](raw/serve230-vltime.json.gz) | mixed | 4,925.97 | 4,398.23 | 4,334.50 | 11.07 | 1.1217× | 1.1063× | 1.0119× | 3/6 |

## Agreement with one slot

On each recorded CPU path, B and C matched A on prompt and generated IDs, text, stop reasons and every pre-sampling score digest. Each FP32 count covers one setting. Paired calls are generation steps that processed both slots in the same graph. The tuned kernel marker appeared in C only.

| Check | Log | Queue | Prompts | Input tokens | Outputs | EOS | FP32 scores | Paired calls B | Paired calls C |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [AVX-512 VNNI](raw/serve230-check.json.gz) | [Log](raw/serve230-check.log.gz) | balanced | 2 | 223 | 128 | 0 | 19,447,808 | 63 | 62 |
| [AVX-512 VNNI](raw/serve230-check.json.gz) | [Log](raw/serve230-check.log.gz) | mixed | 8 | 323 | 48 | 4 | 7,292,928 | 11 | 11 |
| [AVX2](raw/serve230-avx2.json.gz) | [Log](raw/serve230-avx2.log.gz) | balanced | 2 | 223 | 128 | 0 | 19,447,808 | 62 | 62 |
| [AVX2](raw/serve230-avx2.json.gz) | [Log](raw/serve230-avx2.log.gz) | mixed | 8 | 323 | 48 | 4 | 7,292,928 | 11 | 11 |
| [256-bit VNNI](raw/serve230-vl.json.gz) | [Log](raw/serve230-vl.log.gz) | balanced | 2 | 223 | 128 | 0 | 19,447,808 | 62 | 62 |
| [256-bit VNNI](raw/serve230-vl.json.gz) | [Log](raw/serve230-vl.log.gz) | mixed | 8 | 323 | 48 | 4 | 7,292,928 | 11 | 11 |

The one-slot controls also matched the earlier prompt and output IDs, text, stop reasons and score hashes for both queues.

## AVX-512 VNNI timing details

[Original runs](raw/serve230-time.json.gz) · [Log](raw/serve230-time.log.gz)

Every timed command reproduced the one-slot output bytes. First and final answers are complete JSON lines in input order. Each order column shows the median B/C ratio from three rounds. Overall divides the sum of B times by the sum of C times.

| Queue | Interval | A ms | B ms | C ms | B/C | C wins | B first | C first | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced | First answer | 3,275.15 | 5,072.58 | 4,473.97 | 1.0872× | 5/6 | 1.0709× | 1.1036× | 1.1186× |
| balanced | Final answer | 6,650.83 | 5,105.93 | 4,509.56 | 1.0838× | 5/6 | 1.0647× | 1.1028× | 1.1149× |
| balanced | Process exit | 6,729.83 | 5,188.55 | 4,598.77 | 1.0878× | 5/6 | 1.0641× | 1.1114× | 1.1160× |
| mixed | First answer | 632.49 | 711.11 | 925.08 | 1.1064× | 4/6 | 1.1206× | 0.6354× | 0.9433× |
| mixed | Final answer | 4,163.05 | 3,970.19 | 3,915.83 | 1.0176× | 4/6 | 1.0866× | 1.0072× | 1.0263× |
| mixed | Process exit | 4,242.62 | 4,049.39 | 3,995.92 | 1.0166× | 4/6 | 1.0977× | 1.0058× | 1.0257× |

| Process exit B/C | ABC | ACB | BCA | BAC | CAB | CBA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced | 1.0641× | 0.9907× | 1.0605× | 1.2638× | 1.1114× | 1.2385× |
| mixed | 0.9598× | 0.9632× | 1.1025× | 1.0977× | 1.0058× | 1.0273× |

## AVX2 timing details

[Original runs](raw/serve230-a2time.json.gz) · [Log](raw/serve230-a2time.log.gz)

Every timed command reproduced the one-slot output bytes. First and final answers are complete JSON lines in input order. Each order column shows the median B/C ratio from three rounds. Overall divides the sum of B times by the sum of C times.

| Queue | Interval | A ms | B ms | C ms | B/C | C wins | B first | C first | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced | First answer | 3,353.36 | 5,967.77 | 5,363.91 | 1.1059× | 4/6 | 1.2911× | 0.9421× | 1.0824× |
| balanced | Final answer | 7,059.14 | 5,985.01 | 5,387.48 | 1.1032× | 4/6 | 1.2884× | 0.9457× | 1.0810× |
| balanced | Process exit | 7,138.73 | 6,061.77 | 5,467.09 | 1.1016× | 4/6 | 1.2820× | 0.9459× | 1.0781× |
| mixed | First answer | 663.98 | 708.21 | 723.93 | 0.9623× | 3/6 | 0.8980× | 1.0696× | 0.9266× |
| mixed | Final answer | 4,729.05 | 4,513.59 | 4,471.68 | 1.0178× | 3/6 | 0.9981× | 1.0376× | 1.0066× |
| mixed | Process exit | 4,811.87 | 4,595.05 | 4,550.59 | 1.0185× | 3/6 | 0.9989× | 1.0381× | 1.0071× |

| Process exit B/C | ABC | ACB | BCA | BAC | CAB | CBA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced | 1.3230× | 1.0264× | 1.1767× | 1.2820× | 0.8399× | 0.9459× |
| mixed | 0.9989× | 0.9261× | 0.9706× | 1.0591× | 1.0381× | 1.0546× |

## 256-bit VNNI timing details

[Original runs](raw/serve230-vltime.json.gz) · [Log](raw/serve230-vltime.log.gz)

Every timed command reproduced the one-slot output bytes. First and final answers are complete JSON lines in input order. Each order column shows the median B/C ratio from three rounds. Overall divides the sum of B times by the sum of C times.

| Queue | Interval | A ms | B ms | C ms | B/C | C wins | B first | C first | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced | First answer | 3,258.78 | 5,664.28 | 4,953.93 | 1.1776× | 6/6 | 1.1439× | 1.2112× | 1.1488× |
| balanced | Final answer | 6,557.83 | 5,703.07 | 4,969.73 | 1.1764× | 6/6 | 1.1348× | 1.2180× | 1.1489× |
| balanced | Process exit | 6,640.88 | 5,782.32 | 5,052.53 | 1.1681× | 6/6 | 1.1224× | 1.2138× | 1.1440× |
| mixed | First answer | 678.27 | 838.93 | 819.79 | 1.0116× | 4/6 | 1.0119× | 0.9937× | 0.9909× |
| mixed | Final answer | 4,842.48 | 4,312.22 | 4,254.02 | 1.0109× | 3/6 | 1.0455× | 0.9763× | 1.0286× |
| mixed | Process exit | 4,925.97 | 4,398.23 | 4,334.50 | 1.0119× | 3/6 | 1.0466× | 0.9771× | 1.0263× |

| Process exit B/C | ABC | ACB | BCA | BAC | CAB | CBA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced | 1.0556× | 1.2138× | 1.1224× | 1.2332× | 1.2277× | 1.0250× |
| mixed | 0.9561× | 0.9771× | 1.0487× | 1.0466× | 0.8834× | 1.2635× |
