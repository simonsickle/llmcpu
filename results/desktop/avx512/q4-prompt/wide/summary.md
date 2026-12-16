# Prompt processing with a 16×8 Q4_K tile

[Method](README.md) · [Statistics](captures.json) · [Build](build.json) · [Native checks](native.log)

A uses the existing kernel. B requests the transposed 16×8 tile. The two settings must match on every checked score and generated token within each CPU path. Counts cover one setting and include the warm-up. The extra 8- and 16-token probes repeat a subset of the automatic check and are excluded from these totals.

| Model | CPU selection | Console | Requests | Input IDs | Output IDs | FP32 scores | B marker |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| qwen2.5-1.5b | [Automatic](raw/fold141-q2-check.json.gz) | [Log](raw/fold141-q2-check.log.gz) | 13 | 2,527 | 50 | 7,596,800 | 1 |
| qwen2.5-1.5b | [AVX2](raw/fold141-q2-avx2.json.gz) | [Log](raw/fold141-q2-avx2.log.gz) | 5 | 724 | 18 | 2,734,848 | 0 |
| qwen3-4b | [Automatic](raw/fold141-q3-check.json.gz) | [Log](raw/fold141-q3-check.log.gz) | 13 | 2,506 | 50 | 7,596,800 | 1 |
| qwen3-4b | [AVX2](raw/fold141-q3-avx2.json.gz) | [Log](raw/fold141-q3-avx2.log.gz) | 5 | 703 | 18 | 2,734,848 | 0 |

## qwen2.5-1.5b on three workers

[Timings](raw/fold141-q2-time.json.gz) · [Console](raw/fold141-q2-time.log.gz)

Short includes 8, 16, 24 and 32 input tokens. Long includes 128, 256, 512 and 697. Each rate is the median of the six launch rates, using input count divided by server prompt time. Totals add the work and elapsed times within a launch. The warm-up is excluded.

| Input | Tokens | A tokens/s | B tokens/s | Paired A/B time | B wins | A first | B first | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| total | 1,673 | 185.91 | 198.71 | 1.0636× | 5/6 | 1.1277× | 1.0310× | 1.0698× |
| short | 80 | 103.05 | 130.79 | 1.2799× | 6/6 | 1.2700× | 1.4130× | 1.2829× |
| long | 1,593 | 193.95 | 203.08 | 1.0483× | 5/6 | 1.1149× | 1.0243× | 1.0532× |
| 8 | 8 | 45.97 | 73.93 | 1.6489× | 6/6 | 1.7119× | 1.5859× | 1.6203× |
| 16 | 16 | 94.30 | 118.11 | 1.2776× | 5/6 | 1.2515× | 1.3036× | 1.2175× |
| 24 | 24 | 112.71 | 141.40 | 1.2919× | 6/6 | 1.2463× | 1.5110× | 1.3083× |
| 32 | 32 | 144.97 | 155.68 | 1.0832× | 6/6 | 1.0590× | 1.2713× | 1.1270× |
| 128 | 128 | 192.56 | 199.95 | 1.0512× | 5/6 | 1.0303× | 1.0720× | 1.0482× |
| 256 | 256 | 197.89 | 212.41 | 1.0649× | 4/6 | 1.1212× | 1.0347× | 1.0773× |
| 512 | 512 | 215.52 | 203.01 | 0.9672× | 3/6 | 1.1096× | 0.8986× | 1.0127× |
| 697 | 697 | 182.06 | 196.45 | 1.0901× | 5/6 | 1.0648× | 1.1154× | 1.0750× |

The paired ratio is the median A/B elapsed time over six pairs. A value above one favors B. Ties count as zero wins. The order columns separate pairs by first launch. Overall divides the sums of all six times for A and B. The next table gives median times in milliseconds. The first token and request intervals are measured by the client.

| Input | Interval | A ms | B ms | Paired A/B | B wins | A first | B first | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| total | Server prompt | 9,000.62 | 8,426.43 | 1.0636× | 5/6 | 1.1277× | 1.0310× | 1.0698× |
| total | First token | 9,014.74 | 8,440.38 | 1.0638× | 5/6 | 1.1288× | 1.0316× | 1.0697× |
| total | Request | 9,992.40 | 9,381.30 | 1.0644× | 5/6 | 1.1117× | 1.0120× | 1.0637× |
| short | Server prompt | 776.39 | 611.69 | 1.2799× | 6/6 | 1.2700× | 1.4130× | 1.2829× |
| short | First token | 781.43 | 618.89 | 1.2753× | 6/6 | 1.2607× | 1.4007× | 1.2761× |
| short | Request | 1,259.13 | 1,109.39 | 1.1481× | 5/6 | 1.1293× | 1.2194× | 1.1547× |
| long | Server prompt | 8,215.82 | 7,848.80 | 1.0483× | 5/6 | 1.1149× | 1.0243× | 1.0532× |
| long | First token | 8,225.08 | 7,856.48 | 1.0490× | 5/6 | 1.1160× | 1.0252× | 1.0535× |
| long | Request | 8,738.82 | 8,346.42 | 1.0492× | 5/6 | 1.1094× | 1.0143× | 1.0517× |
