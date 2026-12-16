# Prompt row maxima on one Linux CPU

AMD EPYC 9V74 80-Core Processor, CPU 1. c++ (Debian 14.2.0-19) 14.2.0.

[Raw intervals](native.tsv) · [Inputs and compiler options](record.json)

A calls the original 64-column GGML maximum. B tries AVX-512 and calls A on each exceptional row. Each timed interval covers 4,096 tiles. Two warm-up pairs per case are excluded. Times are separate medians in nanoseconds per row. Ratios are medians of the 16 matched A/B intervals or their eight-pair order splits. The last column counts pairs with a context switch during either arm. Every timed pair is included.

| Case | A ns | B ns | A/B | B wins | A first | B first | Switched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hot | 22.85 | 3.89 | 5.748× | 16/16 | 5.748× | 5.776× | 1/16 |
| dense | 22.54 | 3.91 | 5.718× | 16/16 | 5.722× | 5.718× | 2/16 |
| diagonal | 22.54 | 3.91 | 5.707× | 16/16 | 5.646× | 5.771× | 2/16 |
| tail | 22.75 | 3.73 | 6.076× | 16/16 | 6.147× | 6.019× | 0/16 |
| mixed | 22.10 | 8.92 | 2.475× | 16/16 | 2.497× | 2.464× | 0/16 |
| stress | 22.26 | 27.00 | 0.853× | 0/16 | 0.865× | 0.825× | 1/16 |

This isolates row maxima on synthetic scores. It excludes score production, softmax, model loading and token generation. Mixed and stress deliberately trigger fallback on 25% and 100% of rows respectively.
