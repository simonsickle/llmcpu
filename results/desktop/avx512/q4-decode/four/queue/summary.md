# Fixed and queued rows for a single mapped Q4_K input

[Method](README.md) · [All pairs](captures.json) · [Native checks](native.log) · [Build](build.json)

A uses fixed strips. B asks workers to take additional strips from a shared queue. Both request the same four-row dot products. Counts cover one setting, including the warm-up. The marker columns list first uses on A and B. Each CPU path must match its own [earlier score checks](../summary.md).

| Model | CPU path | Console | Prompt IDs | Output IDs | FP32 scores | Four rows A/B | Queue A/B |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| qwen2.5-1.5b | [Automatic](raw/work150-q2-check.json.gz) | [Log](raw/work150-q2-check.log.gz) | 386 | 114 | 17,320,704 | 1/1 | 0/1 |
| qwen2.5-1.5b | [AVX2](raw/work150-q2-avx2.json.gz) | [Log](raw/work150-q2-avx2.log.gz) | 91 | 50 | 7,596,800 | 0/0 | 0/0 |
| qwen3-4b | [Automatic](raw/work150-q3-check.json.gz) | [Log](raw/work150-q3-check.log.gz) | 323 | 114 | 17,320,704 | 1/1 | 0/1 |
| qwen3-4b | [AVX2](raw/work150-q3-avx2.json.gz) | [Log](raw/work150-q3-avx2.log.gz) | 49 | 50 | 7,596,800 | 0/0 | 0/0 |

## qwen2.5-1.5b on three workers

[Raw timings](raw/work150-q2-time.json.gz) · [Log](raw/work150-q2-time.log.gz)

Across the two responses, A delivered 27.60 and B delivered 29.13 tokens/s after the first tokens. This divides 110 by the median sum of first-to-last intervals. Complete requests include the first wait and stream close. The final two rows measure gaps between streamed tokens across both responses.

A and B are separate medians. Paired is the median A/B ratio across six pairs. AB and BA split it by launch order. Overall divides the A and B sums. Above one favors B. A tie counts as zero wins.

| Workload | Interval | A ms | B ms | Paired | B wins | AB | BA | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both requests | Time to first token | 1,920.71 | 1,779.11 | 1.0578× | 5/6 | 1.0332× | 1.1210× | 1.0678× |
| Both requests | First to last token | 3,986.00 | 3,775.99 | 1.0310× | 3/6 | 1.0668× | 0.9951× | 1.0407× |
| Both requests | Complete request | 5,976.81 | 5,633.20 | 1.0397× | 5/6 | 1.0554× | 1.0240× | 1.0495× |
| Both requests | Server decode | 3,986.29 | 3,776.04 | 1.0308× | 3/6 | 1.0664× | 0.9949× | 1.0409× |
| CPU cache question | Time to first token | 304.09 | 354.16 | 0.9361× | 3/6 | 1.0861× | 0.8618× | 0.9340× |
| CPU cache question | First to last token | 1,644.99 | 1,693.77 | 1.0095× | 3/6 | 1.0405× | 0.9869× | 1.0179× |
| CPU cache question | Complete request | 1,952.49 | 2,065.01 | 0.9979× | 3/6 | 1.0494× | 0.9677× | 1.0029× |
| CPU cache question | Server decode | 1,643.48 | 1,693.73 | 1.0096× | 3/6 | 1.0437× | 0.9869× | 1.0180× |
| Library newsletter | Time to first token | 1,640.79 | 1,408.98 | 1.1073× | 5/6 | 1.0295× | 1.1838× | 1.0993× |
| Library newsletter | First to last token | 2,339.58 | 2,082.22 | 1.0034× | 5/6 | 1.0015× | 1.0052× | 1.0579× |
| Library newsletter | Complete request | 4,011.42 | 3,597.46 | 1.0653× | 5/6 | 1.0142× | 1.0856× | 1.0746× |
| Library newsletter | Server decode | 2,342.55 | 2,082.31 | 1.0038× | 5/6 | 1.0016× | 1.0060× | 1.0581× |
| Both requests | p95 gap | 45.91 | 42.60 | 1.0747× | 4/6 | 1.0792× | 0.9856× | 1.0882× |
| Both requests | Longest gap | 55.79 | 55.24 | 1.0487× | 3/6 | 1.1007× | 0.3734× | 0.6576× |

## qwen3-4b on three workers

[Raw timings](raw/work150-q3-time.json.gz) · [Log](raw/work150-q3-time.log.gz)

Across the two responses, A delivered 12.97 and B delivered 12.58 tokens/s after the first tokens. This divides 110 by the median sum of first-to-last intervals. Complete requests include the first wait and stream close. The final two rows measure gaps between streamed tokens across both responses.

A and B are separate medians. Paired is the median A/B ratio across six pairs. AB and BA split it by launch order. Overall divides the A and B sums. Above one favors B. A tie counts as zero wins.

| Workload | Interval | A ms | B ms | Paired | B wins | AB | BA | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both requests | Time to first token | 3,959.57 | 4,135.32 | 0.9737× | 1/6 | 0.9753× | 0.9720× | 0.9644× |
| Both requests | First to last token | 8,481.29 | 8,743.76 | 0.9967× | 3/6 | 1.0132× | 0.9803× | 0.9854× |
| Both requests | Complete request | 12,397.21 | 12,826.66 | 0.9891× | 3/6 | 1.0006× | 0.9776× | 0.9786× |
| Both requests | Server decode | 8,482.96 | 8,744.66 | 0.9966× | 3/6 | 1.0132× | 0.9801× | 0.9855× |
| CPU cache question | Time to first token | 550.11 | 535.31 | 1.0622× | 4/6 | 1.2105× | 1.0062× | 1.0262× |
| CPU cache question | First to last token | 3,094.89 | 3,622.55 | 0.9222× | 1/6 | 0.9949× | 0.8557× | 0.9407× |
| CPU cache question | Complete request | 3,632.38 | 4,170.07 | 0.9253× | 2/6 | 1.0225× | 0.8594× | 0.9520× |
| CPU cache question | Server decode | 3,094.92 | 3,622.55 | 0.9222× | 1/6 | 0.9949× | 0.8557× | 0.9405× |
| Library newsletter | Time to first token | 3,437.39 | 3,567.79 | 0.9461× | 1/6 | 0.9412× | 0.9858× | 0.9550× |
| Library newsletter | First to last token | 5,341.23 | 5,121.21 | 1.0019× | 3/6 | 0.9591× | 1.0694× | 1.0164× |
| Library newsletter | Complete request | 8,733.11 | 8,601.98 | 0.9967× | 3/6 | 0.9456× | 1.0351× | 0.9910× |
| Library newsletter | Server decode | 5,342.34 | 5,122.11 | 1.0022× | 3/6 | 0.9591× | 1.0690× | 1.0167× |
| Both requests | p95 gap | 102.90 | 97.86 | 1.0415× | 4/6 | 1.0784× | 1.0341× | 1.0098× |
| Both requests | Longest gap | 117.11 | 181.62 | 0.7637× | 1/6 | 0.9133× | 0.5811× | 0.8336× |
