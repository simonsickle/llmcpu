# Four mapped Q5_K rows per activation

[Method](README.md) · [Build](build.json) · [Statistics](captures.json) · [Native checks](native.log)

A runs the existing single-row code. B requests groups of four rows. Each check compares the two settings under the same CPU dispatch. Counts include the warm-up and describe one setting. The last column counts B’s first-use marker. AVX2 must leave it at zero. These are fixed-length requests with EOS ignored. The checks include 16 warm-up tokens and 112 measured tokens.

| Model | CPU path | Console | Requests | Prompt IDs | Output IDs | EOS | FP32 scores | x4 marker |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| danube3-0.5b-q5 | [Automatic](raw/gemv301-danube-check.json.gz) | [Log](raw/gemv301-danube-check.log.gz) | 3 | 368 | 128 | 0 | 4,096,000 | 1 |
| qwen2.5-1.5b-q5 | [Automatic](raw/gemv301-q2-check.json.gz) | [Log](raw/gemv301-q2-check.log.gz) | 3 | 386 | 128 | 0 | 19,447,808 | 1 |
| danube3-0.5b-q5 | [AVX2](raw/gemv301-danube-avx2.json.gz) | [Log](raw/gemv301-danube-avx2.log.gz) | 3 | 368 | 128 | 0 | 4,096,000 | 0 |
| qwen2.5-1.5b-q5 | [AVX2](raw/gemv301-q2-avx2.json.gz) | [Log](raw/gemv301-q2-avx2.log.gz) | 3 | 386 | 128 | 0 | 19,447,808 | 0 |

## danube3-0.5b-q5 with three workers

[Original timings](raw/gemv301-danube-time.json.gz) · [Console](raw/gemv301-danube-time.log.gz)

Excluding each first token, the two requests delivered 110 tokens at 80.76 tokens/s with A and 82.27 tokens/s with B. These rates divide 110 by the median sum of the two first-to-last intervals. Complete request time includes prompt processing and the end of the stream. Tokenization and startup are outside the clock.

A and B show separate medians. The paired ratio is the median of eight A/B times. AB and BA separate those ratios by launch order. Overall divides the sums of the times. A ratio above one favors B. Ties count as zero wins.

| Workload | Interval | A ms | B ms | Paired | B wins | AB | BA | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both requests | Time to first token | 546.32 | 555.32 | 0.9919× | 4/8 | 1.0292× | 0.9325× | 0.9931× |
| Both requests | First to last token | 1,362.03 | 1,337.02 | 1.0364× | 5/8 | 1.1026× | 1.0041× | 1.0522× |
| Both requests | Complete request | 1,881.02 | 1,921.58 | 1.0021× | 4/8 | 1.0683× | 0.9636× | 1.0346× |
| Both requests | Server decode | 1,360.70 | 1,336.84 | 1.0339× | 5/8 | 1.1000× | 1.0013× | 1.0511× |
| CPU cache question | Time to first token | 71.64 | 67.65 | 1.0009× | 4/8 | 1.0439× | 0.9527× | 0.9808× |
| CPU cache question | First to last token | 444.57 | 462.76 | 1.0934× | 5/8 | 0.9584× | 1.1794× | 1.1123× |
| CPU cache question | Complete request | 514.01 | 550.69 | 1.0794× | 5/8 | 0.9624× | 1.1471× | 1.0946× |
| CPU cache question | Server decode | 444.58 | 462.85 | 1.0889× | 5/8 | 0.9583× | 1.1679× | 1.1107× |
| Library newsletter | Time to first token | 468.90 | 474.37 | 0.9809× | 3/8 | 1.0148× | 0.9434× | 0.9951× |
| Library newsletter | First to last token | 858.78 | 836.99 | 1.0207× | 4/8 | 1.1039× | 0.9473× | 1.0190× |
| Library newsletter | Complete request | 1,327.24 | 1,296.71 | 1.0099× | 4/8 | 1.0760× | 0.9629× | 1.0099× |
| Library newsletter | Server decode | 858.78 | 837.09 | 1.0207× | 4/8 | 1.0996× | 0.9475× | 1.0181× |

## qwen2.5-1.5b-q5 with three workers

[Original timings](raw/gemv301-q2-time.json.gz) · [Console](raw/gemv301-q2-time.log.gz)

Excluding each first token, the two requests delivered 110 tokens at 27.25 tokens/s with A and 33.68 tokens/s with B. These rates divide 110 by the median sum of the two first-to-last intervals. Complete request time includes prompt processing and the end of the stream. Tokenization and startup are outside the clock.

A and B show separate medians. The paired ratio is the median of eight A/B times. AB and BA separate those ratios by launch order. Overall divides the sums of the times. A ratio above one favors B. Ties count as zero wins.

| Workload | Interval | A ms | B ms | Paired | B wins | AB | BA | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both requests | Time to first token | 1,654.26 | 1,732.31 | 0.9516× | 2/8 | 0.9519× | 0.9516× | 0.9906× |
| Both requests | First to last token | 4,036.40 | 3,266.26 | 1.2177× | 8/8 | 1.2177× | 1.2637× | 1.2499× |
| Both requests | Complete request | 5,859.19 | 4,941.78 | 1.1708× | 8/8 | 1.1708× | 1.1565× | 1.1610× |
| Both requests | Server decode | 4,036.22 | 3,268.61 | 1.2171× | 8/8 | 1.2171× | 1.2629× | 1.2498× |
| CPU cache question | Time to first token | 293.77 | 304.26 | 0.9692× | 1/8 | 0.9801× | 0.9402× | 0.9474× |
| CPU cache question | First to last token | 1,791.67 | 1,294.64 | 1.3551× | 8/8 | 1.3104× | 1.4409× | 1.3795× |
| CPU cache question | Complete request | 2,084.98 | 1,614.01 | 1.2801× | 8/8 | 1.2569× | 1.3443× | 1.2971× |
| CPU cache question | Server decode | 1,791.52 | 1,294.65 | 1.3517× | 8/8 | 1.3090× | 1.4398× | 1.3786× |
| Library newsletter | Time to first token | 1,363.07 | 1,428.78 | 0.9583× | 2/8 | 0.9567× | 0.9605× | 1.0002× |
| Library newsletter | First to last token | 2,219.15 | 1,954.97 | 1.1555× | 8/8 | 1.1559× | 1.1278× | 1.1622× |
| Library newsletter | Complete request | 3,596.44 | 3,383.82 | 1.0809× | 8/8 | 1.1027× | 1.0626× | 1.0948× |
| Library newsletter | Server decode | 2,219.26 | 1,955.01 | 1.1559× | 8/8 | 1.1578× | 1.1263× | 1.1625× |
