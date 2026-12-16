# Four mapped Q4_K rows per activation

[Method](README.md) · [Build](build.json) · [Statistics](captures.json) · [Native checks](native.log)

A runs the existing single-row code. B requests groups of four rows. Each check compares the two settings under the same CPU dispatch. Counts include the warm-up and describe one setting. The last column counts B’s first-use marker. AVX2 must leave it at zero.

| Model | CPU path | Console | Requests | Prompt IDs | Output IDs | EOS | FP32 scores | x4 marker |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen2.5-1.5b | [Automatic](raw/gemv131-q2-check.json.gz) | [Log](raw/gemv131-q2-check.log.gz) | 3 | 386 | 114 | 1 | 17,320,704 | 1 |
| qwen2.5-1.5b | [AVX2](raw/gemv131-q2-avx2.json.gz) | [Log](raw/gemv131-q2-avx2.log.gz) | 2 | 91 | 50 | 1 | 7,596,800 | 0 |
| qwen3-4b | [Automatic](raw/gemv131-q3-check.json.gz) | [Log](raw/gemv131-q3-check.log.gz) | 3 | 323 | 114 | 1 | 17,320,704 | 1 |
| qwen3-4b | [AVX2](raw/gemv131-q3-avx2.json.gz) | [Log](raw/gemv131-q3-avx2.log.gz) | 2 | 49 | 50 | 1 | 7,596,800 | 0 |

## qwen2.5-1.5b with three workers

[Original timings](raw/gemv131-q2-time.json.gz) · [Console](raw/gemv131-q2-time.log.gz)

Excluding each first token, the two requests delivered 110 tokens at 23.20 tokens/s with A and 27.22 tokens/s with B. These rates divide 110 by the median sum of the two first-to-last intervals. Complete request time includes prompt processing and the end of the stream. Tokenization and startup are outside the clock.

A and B show separate medians. The paired ratio is the median of six A/B times. AB and BA separate those ratios by launch order. Overall divides the sums of the times. A ratio above one favors B. Ties count as zero wins.

| Workload | Interval | A ms | B ms | Paired | B wins | AB | BA | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both requests | Time to first token | 1,858.01 | 2,074.29 | 0.9038× | 1/6 | 0.8190× | 0.9812× | 0.8905× |
| Both requests | First to last token | 4,741.50 | 4,041.45 | 1.1270× | 6/6 | 1.0660× | 1.4379× | 1.2193× |
| Both requests | Complete request | 6,619.49 | 6,116.53 | 1.0749× | 4/6 | 0.9846× | 1.2249× | 1.1067× |
| Both requests | Server decode | 4,740.02 | 4,041.29 | 1.1263× | 6/6 | 1.0660× | 1.4379× | 1.2190× |
| CPU cache question | Time to first token | 339.68 | 377.75 | 0.8882× | 2/6 | 0.8183× | 1.0064× | 0.8593× |
| CPU cache question | First to last token | 1,948.40 | 1,579.91 | 1.1752× | 6/6 | 1.1378× | 1.6809× | 1.2968× |
| CPU cache question | Complete request | 2,284.11 | 2,022.92 | 1.1006× | 6/6 | 1.0184× | 1.5371× | 1.2090× |
| CPU cache question | Server decode | 1,946.31 | 1,580.37 | 1.1748× | 6/6 | 1.1369× | 1.6816× | 1.2960× |
| Library newsletter | Time to first token | 1,546.42 | 1,726.13 | 0.9020× | 2/6 | 0.8037× | 1.0045× | 0.8977× |
| Library newsletter | First to last token | 2,860.68 | 2,441.43 | 1.1683× | 5/6 | 1.0183× | 1.2729× | 1.1694× |
| Library newsletter | Complete request | 4,398.20 | 4,159.64 | 1.0728× | 4/6 | 0.9167× | 1.0771× | 1.0580× |
| Library newsletter | Server decode | 2,861.78 | 2,441.46 | 1.1686× | 5/6 | 1.0186× | 1.2729× | 1.1694× |

## qwen3-4b with three workers

[Original timings](raw/gemv131-q3-time.json.gz) · [Console](raw/gemv131-q3-time.log.gz)

Excluding each first token, the two requests delivered 110 tokens at 9.63 tokens/s with A and 11.64 tokens/s with B. These rates divide 110 by the median sum of the two first-to-last intervals. Complete request time includes prompt processing and the end of the stream. Tokenization and startup are outside the clock.

A and B show separate medians. The paired ratio is the median of six A/B times. AB and BA separate those ratios by launch order. Overall divides the sums of the times. A ratio above one favors B. Ties count as zero wins.

| Workload | Interval | A ms | B ms | Paired | B wins | AB | BA | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both requests | Time to first token | 4,522.24 | 4,794.39 | 0.9309× | 2/6 | 0.9022× | 0.9590× | 0.9683× |
| Both requests | First to last token | 11,417.26 | 9,450.83 | 1.2050× | 6/6 | 1.1844× | 1.2685× | 1.1866× |
| Both requests | Complete request | 16,038.62 | 14,454.88 | 1.1314× | 6/6 | 1.0872× | 1.1660× | 1.1148× |
| Both requests | Server decode | 11,423.73 | 9,452.52 | 1.2053× | 6/6 | 1.1845× | 1.2688× | 1.1868× |
| CPU cache question | Time to first token | 592.53 | 628.12 | 0.9826× | 3/6 | 1.0006× | 0.9645× | 0.9412× |
| CPU cache question | First to last token | 4,699.49 | 3,855.45 | 1.2389× | 6/6 | 1.2281× | 1.3057× | 1.2211× |
| CPU cache question | Complete request | 5,292.77 | 4,461.93 | 1.2199× | 5/6 | 1.2175× | 1.2258× | 1.1831× |
| CPU cache question | Server decode | 4,702.26 | 3,855.38 | 1.2392× | 6/6 | 1.2282× | 1.3057× | 1.2210× |
| Library newsletter | Time to first token | 3,923.44 | 4,191.82 | 0.9410× | 2/6 | 0.8897× | 0.9923× | 0.9723× |
| Library newsletter | First to last token | 6,664.62 | 5,725.23 | 1.1666× | 6/6 | 1.1408× | 1.1924× | 1.1633× |
| Library newsletter | Complete request | 10,620.43 | 10,025.17 | 1.0956× | 6/6 | 1.0310× | 1.1362× | 1.0837× |
| Library newsletter | Server decode | 6,668.16 | 5,725.46 | 1.1665× | 6/6 | 1.1407× | 1.1924× | 1.1636× |
