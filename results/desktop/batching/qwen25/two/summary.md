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
