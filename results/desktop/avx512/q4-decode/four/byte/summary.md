# Byte dot products in the four-row Q4_K decoder

[Method](README.md) · [Build](build.json) · [Statistics](captures.json) · [Native checks](native.log)

Both settings request four rows at a time. A uses the earlier multiply-add loop. B requests byte dot products. The marker counts use of the new loop. EOS is ignored for fixed-length work. Counts include 16 warm-up tokens and 112 measured tokens. Each check compares the two settings under the same CPU dispatch. Counts include the warm-up and describe one setting. The last column counts B’s first-use marker. AVX2 must leave it at zero.

| Model | CPU path | Console | Requests | Prompt IDs | Output IDs | EOS | FP32 scores | Byte-dot marker |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen2.5-1.5b | [Automatic](raw/dot302-q2-check.json.gz) | [Log](raw/dot302-q2-check.log.gz) | 3 | 386 | 128 | 0 | 19,447,808 | 1 |
| qwen3-4b | [Automatic](raw/dot302-q3-check.json.gz) | [Log](raw/dot302-q3-check.log.gz) | 3 | 323 | 128 | 0 | 19,447,808 | 1 |
| qwen2.5-1.5b | [AVX2](raw/dot302-q2-avx2.json.gz) | [Log](raw/dot302-q2-avx2.log.gz) | 3 | 386 | 128 | 0 | 19,447,808 | 0 |
| qwen3-4b | [AVX2](raw/dot302-q3-avx2.json.gz) | [Log](raw/dot302-q3-avx2.log.gz) | 3 | 323 | 128 | 0 | 19,447,808 | 0 |

## qwen2.5-1.5b with three workers

[Original timings](raw/dot302-q2-time.json.gz) · [Console](raw/dot302-q2-time.log.gz)

Excluding each first token, the two requests delivered 110 tokens at 35.80 tokens/s with A and 38.21 tokens/s with B. These rates divide 110 by the median sum of the two first-to-last intervals. Complete request time includes prompt processing and the end of the stream. Tokenization and startup are outside the clock.

A and B show separate medians. The paired ratio is the median of eight A/B times. AB and BA separate those ratios by launch order. Overall divides the sums of the times. A ratio above one favors B. Ties count as zero wins.

| Workload | Interval | A ms | B ms | Paired | B wins | AB | BA | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both requests | Time to first token | 1,596.19 | 1,600.61 | 1.0086× | 6/8 | 1.0086× | 1.0122× | 1.0166× |
| Both requests | First to last token | 3,072.53 | 2,878.79 | 1.1107× | 5/8 | 1.0032× | 1.1469× | 1.0487× |
| Both requests | Complete request | 4,724.24 | 4,479.79 | 1.0645× | 5/8 | 1.0035× | 1.0884× | 1.0374× |
| Both requests | Server decode | 3,070.68 | 2,882.09 | 1.1095× | 5/8 | 1.0025× | 1.1475× | 1.0486× |
| CPU cache question | Time to first token | 287.07 | 284.05 | 1.0096× | 5/8 | 0.9963× | 1.0432× | 1.0120× |
| CPU cache question | First to last token | 1,249.27 | 1,209.29 | 1.0188× | 4/8 | 0.9543× | 1.0911× | 1.0256× |
| CPU cache question | Complete request | 1,550.80 | 1,501.53 | 1.0261× | 4/8 | 0.9649× | 1.0850× | 1.0232× |
| CPU cache question | Server decode | 1,250.59 | 1,210.75 | 1.0189× | 4/8 | 0.9552× | 1.0940× | 1.0259× |
| Library newsletter | Time to first token | 1,308.20 | 1,298.37 | 1.0179× | 6/8 | 1.0115× | 1.0197× | 1.0177× |
| Library newsletter | First to last token | 1,847.52 | 1,658.22 | 1.0976× | 6/8 | 1.0070× | 1.1180× | 1.0662× |
| Library newsletter | Complete request | 3,170.33 | 3,024.83 | 1.0526× | 6/8 | 0.9956× | 1.0526× | 1.0448× |
| Library newsletter | Server decode | 1,845.67 | 1,660.09 | 1.0963× | 6/8 | 1.0058× | 1.1166× | 1.0658× |

## qwen3-4b with three workers

[Original timings](raw/dot302-q3-time.json.gz) · [Console](raw/dot302-q3-time.log.gz)

Excluding each first token, the two requests delivered 110 tokens at 16.12 tokens/s with A and 16.25 tokens/s with B. These rates divide 110 by the median sum of the two first-to-last intervals. Complete request time includes prompt processing and the end of the stream. Tokenization and startup are outside the clock.

A and B show separate medians. The paired ratio is the median of eight A/B times. AB and BA separate those ratios by launch order. Overall divides the sums of the times. A ratio above one favors B. Ties count as zero wins.

| Workload | Interval | A ms | B ms | Paired | B wins | AB | BA | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both requests | Time to first token | 3,721.58 | 3,726.43 | 1.0046× | 5/8 | 1.0158× | 0.9825× | 0.9998× |
| Both requests | First to last token | 6,823.28 | 6,770.63 | 1.0013× | 4/8 | 1.0534× | 1.0013× | 1.0163× |
| Both requests | Complete request | 10,627.91 | 10,502.50 | 0.9988× | 4/8 | 1.0399× | 0.9988× | 1.0106× |
| Both requests | Server decode | 6,823.30 | 6,772.73 | 1.0013× | 4/8 | 1.0534× | 1.0013× | 1.0161× |
| CPU cache question | Time to first token | 490.61 | 485.28 | 0.9973× | 4/8 | 1.0868× | 0.9638× | 1.0017× |
| CPU cache question | First to last token | 2,769.88 | 2,791.72 | 0.9985× | 4/8 | 1.1417× | 0.9275× | 1.0332× |
| CPU cache question | Complete request | 3,354.80 | 3,313.87 | 0.9973× | 4/8 | 1.1339× | 0.9338× | 1.0285× |
| CPU cache question | Server decode | 2,772.83 | 2,793.85 | 0.9979× | 4/8 | 1.1415× | 0.9268× | 1.0329× |
| Library newsletter | Time to first token | 3,220.88 | 3,225.05 | 1.0050× | 5/8 | 1.0050× | 0.9858× | 0.9995× |
| Library newsletter | First to last token | 4,131.44 | 4,008.33 | 1.0635× | 5/8 | 1.0968× | 0.9858× | 1.0046× |
| Library newsletter | Complete request | 7,311.19 | 7,295.64 | 1.0285× | 5/8 | 1.0609× | 0.9932× | 1.0024× |
| Library newsletter | Server decode | 4,131.43 | 4,008.34 | 1.0635× | 5/8 | 1.0967× | 0.9859× | 1.0043× |
