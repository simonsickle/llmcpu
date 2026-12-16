# Short Qwen questions with automatic KV paging on Linux

[Method](README.md) · [Recorded statistics](captures.json) · [Launcher change](release.patch.gz) · [Build manifest](launch.sha256)

A uses `--tuned-ops` with `LLMCPU_KV_PAGES=0`. B uses ordinary chat on Qwen3 0.6B and `--tuned-ops` on both larger models. Each pair uses the same model, worker count, weight layout and operators.

## Answers and peak memory

Within each check both settings matched on output text, generated IDs and vocabulary scores. Token and score counts are for one setting. Peak memory is the server’s Linux resident high-water mark through the answer, including model pages. These are individual samples.

| Model | Workers | Path | Log | Question and context | Input IDs | Output IDs | Stop | FP32 values | KV MiB | A peak MiB | B peak MiB | A − B MiB |
| --- | ---: | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| qwen3-0.6b | 3 | [AVX-512](raw/quick174-small-check.json.gz) | [Log](raw/quick174-small-check.log.gz) | City, 4,096 | 26 | 2 | stop | 303,872 | 448 | 1,122.7 | 677.4 | 445.2 |
| qwen3-0.6b | 3 | [AVX-512](raw/quick174-small-check.json.gz) | [Log](raw/quick174-small-check.log.gz) | City, 8,192 | 26 | 2 | stop | 303,872 | 896 | 1,570.9 | 677.8 | 893.1 |
| qwen3-0.6b | 3 | [AVX-512](raw/quick174-small-check.json.gz) | [Log](raw/quick174-small-check.log.gz) | CPU cache, 4,096 | 37 | 101 | stop | 15,345,536 | 448 | 1,123.3 | 690.3 | 433.0 |
| qwen3-0.6b | 3 | [AVX2](raw/quick174-small-avx2.json.gz) | [Log](raw/quick174-small-avx2.log.gz) | City, 4,096 | 26 | 2 | stop | 303,872 | 448 | 1,122.8 | 677.8 | 445.0 |
| qwen3-0.6b | 3 | [AVX2](raw/quick174-small-avx2.json.gz) | [Log](raw/quick174-small-avx2.log.gz) | City, 8,192 | 26 | 2 | stop | 303,872 | 896 | 1,571.0 | 678.0 | 893.0 |
| qwen3-0.6b | 3 | [AVX2](raw/quick174-small-avx2.json.gz) | [Log](raw/quick174-small-avx2.log.gz) | CPU cache, 4,096 | 37 | 101 | stop | 15,345,536 | 448 | 1,123.4 | 690.4 | 432.9 |
| qwen3-0.6b | 4 | [AVX-512](raw/quick174-four-check.json.gz) | [Log](raw/quick174-four-check.log.gz) | City, 4,096 | 26 | 2 | stop | 303,872 | 448 | 1,123.0 | 677.7 | 445.3 |
| qwen3-0.6b | 4 | [AVX-512](raw/quick174-four-check.json.gz) | [Log](raw/quick174-four-check.log.gz) | City, 8,192 | 26 | 2 | stop | 303,872 | 896 | 1,570.8 | 678.2 | 892.7 |
| qwen3-0.6b | 4 | [AVX-512](raw/quick174-four-check.json.gz) | [Log](raw/quick174-four-check.log.gz) | CPU cache, 4,096 | 37 | 101 | stop | 15,345,536 | 448 | 1,123.6 | 690.8 | 432.7 |
| qwen3-0.6b | 4 | [AVX2](raw/quick174-four-avx2.json.gz) | [Log](raw/quick174-four-avx2.log.gz) | City, 4,096 | 26 | 2 | stop | 303,872 | 448 | 1,123.2 | 677.9 | 445.3 |
| qwen3-0.6b | 4 | [AVX2](raw/quick174-four-avx2.json.gz) | [Log](raw/quick174-four-avx2.log.gz) | City, 8,192 | 26 | 2 | stop | 303,872 | 896 | 1,571.2 | 678.4 | 892.7 |
| qwen3-0.6b | 4 | [AVX2](raw/quick174-four-avx2.json.gz) | [Log](raw/quick174-four-avx2.log.gz) | CPU cache, 4,096 | 37 | 101 | stop | 15,345,536 | 448 | 1,123.6 | 691.0 | 432.6 |
| qwen2.5-1.5b | 3 | [AVX-512](raw/quick174-q2-check.json.gz) | [Log](raw/quick174-q2-check.log.gz) | City, 4,096 | 43 | 2 | stop | 303,872 | 112 | 1,122.9 | 1,012.7 | 110.3 |
| qwen2.5-1.5b | 3 | [AVX-512](raw/quick174-q2-check.json.gz) | [Log](raw/quick174-q2-check.log.gz) | City, 8,192 | 43 | 2 | stop | 303,872 | 224 | 1,235.4 | 1,012.8 | 222.6 |
| qwen2.5-1.5b | 3 | [AVX-512](raw/quick174-q2-check.json.gz) | [Log](raw/quick174-q2-check.log.gz) | CPU cache, 4,096 | 54 | 49 | stop | 7,444,864 | 112 | 1,126.7 | 1,017.7 | 109.0 |
| qwen2.5-1.5b | 3 | [AVX2](raw/quick174-q2-avx2.json.gz) | [Log](raw/quick174-q2-avx2.log.gz) | City, 4,096 | 43 | 2 | stop | 303,872 | 112 | 1,123.7 | 1,012.6 | 111.1 |
| qwen2.5-1.5b | 3 | [AVX2](raw/quick174-q2-avx2.json.gz) | [Log](raw/quick174-q2-avx2.log.gz) | City, 8,192 | 43 | 2 | stop | 303,872 | 224 | 1,235.4 | 1,013.2 | 222.2 |
| qwen2.5-1.5b | 3 | [AVX2](raw/quick174-q2-avx2.json.gz) | [Log](raw/quick174-q2-avx2.log.gz) | CPU cache, 4,096 | 54 | 49 | stop | 7,444,864 | 112 | 1,126.6 | 1,017.4 | 109.2 |
| qwen3-4b | 3 | [AVX-512](raw/quick174-q3-check.json.gz) | [Log](raw/quick174-q3-check.log.gz) | City, 4,096 | 22 | 2 | stop | 303,872 | 576 | 3,024.3 | 2,451.6 | 572.7 |
| qwen3-4b | 3 | [AVX-512](raw/quick174-q3-check.json.gz) | [Log](raw/quick174-q3-check.log.gz) | City, 8,192 | 22 | 2 | stop | 303,872 | 1,152 | 3,599.9 | 2,451.5 | 1,148.4 |
| qwen3-4b | 3 | [AVX-512](raw/quick174-q3-check.json.gz) | [Log](raw/quick174-q3-check.log.gz) | CPU cache, 4,096 | 33 | 77 | stop | 11,699,072 | 576 | 3,026.1 | 2,465.7 | 560.4 |
| qwen3-4b | 3 | [AVX2](raw/quick174-q3-avx2.json.gz) | [Log](raw/quick174-q3-avx2.log.gz) | City, 4,096 | 22 | 2 | stop | 303,872 | 576 | 3,024.3 | 2,451.8 | 572.5 |
| qwen3-4b | 3 | [AVX2](raw/quick174-q3-avx2.json.gz) | [Log](raw/quick174-q3-avx2.log.gz) | City, 8,192 | 22 | 2 | stop | 303,872 | 1,152 | 3,600.3 | 2,452.0 | 1,148.4 |
| qwen3-4b | 3 | [AVX2](raw/quick174-q3-avx2.json.gz) | [Log](raw/quick174-q3-avx2.log.gz) | CPU cache, 4,096 | 33 | 77 | stop | 11,699,072 | 576 | 3,026.3 | 2,465.8 | 560.5 |

## qwen3-0.6b on 3 workers

[Raw launches](raw/quick174-small-time.json.gz) · [Transcript](raw/quick174-small-time.log.gz)

First byte and exit times start before launching Python. The minor fault count includes the launcher and server. A and B show medians. Paired ratios above one favor B. AB and BA split the paired medians by launch order. Overall divides summed measurements.

| Question and context | Measure | A | B | Paired A/B | B wins | AB | BA | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| City, 4,096 | First byte ms | 909.55 | 516.85 | 2.4972× | 5/8 | 2.4972× | 1.6357× | 1.6871× |
| City, 4,096 | Exit ms | 1,065.71 | 740.43 | 1.6915× | 5/8 | 2.2472× | 0.9332× | 1.4724× |
| City, 4,096 | Minor faults | 148,112.50 | 34,209.50 | 4.3291× | 8/8 | 4.3291× | 4.3291× | 4.3299× |
| City, 8,192 | First byte ms | 1,975.24 | 413.94 | 4.8792× | 8/8 | 4.3835× | 5.1123× | 4.1192× |
| City, 8,192 | Exit ms | 2,126.74 | 516.11 | 4.0424× | 8/8 | 3.8239× | 4.0828× | 3.5016× |
| City, 8,192 | Minor faults | 262,835.50 | 34,246.00 | 7.6748× | 8/8 | 7.6744× | 7.6748× | 7.6734× |
| CPU cache, 4,096 | First byte ms | 611.99 | 498.90 | 1.2767× | 3/4 | 0.8862× | 1.8322× | 1.2031× |
| CPU cache, 4,096 | Exit ms | 3,725.76 | 3,579.29 | 1.1594× | 3/4 | 1.0480× | 1.1594× | 1.0999× |
| CPU cache, 4,096 | Minor faults | 148,245.00 | 37,414.00 | 3.9623× | 4/4 | 3.9623× | 3.9584× | 3.9603× |

## qwen3-0.6b on 4 workers

[Raw launches](raw/quick174-four-time.json.gz) · [Transcript](raw/quick174-four-time.log.gz)

First byte and exit times start before launching Python. The minor fault count includes the launcher and server. A and B show medians. Paired ratios above one favor B. AB and BA split the paired medians by launch order. Overall divides summed measurements.

| Question and context | Measure | A | B | Paired A/B | B wins | AB | BA | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| City, 4,096 | First byte ms | 1,029.95 | 395.40 | 2.4548× | 7/8 | 2.4548× | 2.1192× | 2.1410× |
| City, 4,096 | Exit ms | 1,177.63 | 545.01 | 2.2576× | 7/8 | 2.2923× | 1.8213× | 1.8863× |
| City, 4,096 | Minor faults | 148,340.50 | 34,443.00 | 4.3067× | 8/8 | 4.3057× | 4.3074× | 4.3065× |
| City, 8,192 | First byte ms | 1,893.15 | 381.35 | 4.6545× | 8/8 | 3.3522× | 5.1197× | 3.4975× |
| City, 8,192 | Exit ms | 2,042.61 | 480.19 | 4.0873× | 8/8 | 3.0994× | 4.3751× | 3.1806× |
| City, 8,192 | Minor faults | 263,072.00 | 34,488.50 | 7.6284× | 8/8 | 7.6255× | 7.6284× | 7.6263× |
| CPU cache, 4,096 | First byte ms | 704.48 | 380.83 | 1.7486× | 3/4 | 1.9483× | 1.7486× | 1.6570× |
| CPU cache, 4,096 | Exit ms | 3,535.34 | 3,163.96 | 1.0995× | 2/4 | 1.0995× | 1.1622× | 1.1043× |
| CPU cache, 4,096 | Minor faults | 148,574.50 | 37,733.50 | 3.9387× | 4/4 | 3.9483× | 3.9249× | 3.9365× |

## qwen2.5-1.5b on 3 workers

[Raw launches](raw/quick174-q2-time.json.gz) · [Transcript](raw/quick174-q2-time.log.gz)

First byte and exit times start before launching Python. The minor fault count includes the launcher and server. A and B show medians. Paired ratios above one favor B. AB and BA split the paired medians by launch order. Overall divides summed measurements.

| Question and context | Measure | A | B | Paired A/B | B wins | AB | BA | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| City, 4,096 | First byte ms | 593.76 | 569.86 | 1.0179× | 5/8 | 0.9397× | 1.2338× | 1.0999× |
| City, 4,096 | Exit ms | 700.20 | 798.36 | 0.9878× | 4/8 | 0.7665× | 1.2719× | 1.0222× |
| City, 4,096 | Minor faults | 69,407.00 | 40,998.50 | 1.6919× | 8/8 | 1.6932× | 1.6919× | 1.6924× |
| City, 8,192 | First byte ms | 908.60 | 560.32 | 1.4622× | 8/8 | 1.6511× | 1.3366× | 1.6171× |
| City, 8,192 | Exit ms | 1,064.55 | 668.38 | 1.3406× | 8/8 | 1.6025× | 1.2476× | 1.5288× |
| City, 8,192 | Minor faults | 98,070.00 | 41,058.00 | 2.3883× | 8/8 | 2.3873× | 2.3932× | 2.3890× |
| CPU cache, 4,096 | First byte ms | 700.01 | 749.36 | 1.0036× | 2/4 | 0.9154× | 1.1579× | 1.0097× |
| CPU cache, 4,096 | Exit ms | 2,980.31 | 2,693.98 | 1.0709× | 3/4 | 1.0169× | 1.1070× | 1.0595× |
| CPU cache, 4,096 | Minor faults | 69,775.50 | 41,737.50 | 1.6732× | 4/4 | 1.6762× | 1.6664× | 1.6713× |

## qwen3-4b on 3 workers

[Raw launches](raw/quick174-q3-time.json.gz) · [Transcript](raw/quick174-q3-time.log.gz)

First byte and exit times start before launching Python. The minor fault count includes the launcher and server. A and B show medians. Paired ratios above one favor B. AB and BA split the paired medians by launch order. Overall divides summed measurements.

| Question and context | Measure | A | B | Paired A/B | B wins | AB | BA | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| City, 4,096 | First byte ms | 1,520.09 | 903.43 | 1.4683× | 8/8 | 1.7351× | 1.3993× | 1.6160× |
| City, 4,096 | Exit ms | 1,733.43 | 1,167.15 | 1.3967× | 8/8 | 1.3344× | 1.3967× | 1.4948× |
| City, 4,096 | Minor faults | 211,690.00 | 65,067.50 | 3.2537× | 8/8 | 3.2537× | 3.2525× | 3.2524× |
| City, 8,192 | First byte ms | 3,485.80 | 858.24 | 3.7523× | 8/8 | 3.8288× | 3.6698× | 3.5184× |
| City, 8,192 | Exit ms | 3,689.88 | 1,054.09 | 3.4019× | 8/8 | 3.4952× | 3.3378× | 3.2104× |
| City, 8,192 | Minor faults | 359,143.50 | 65,219.00 | 5.5064× | 8/8 | 5.5084× | 5.5064× | 5.5106× |
| CPU cache, 4,096 | First byte ms | 1,547.00 | 1,278.89 | 1.3458× | 4/4 | 1.1779× | 1.4681× | 1.3231× |
| CPU cache, 4,096 | Exit ms | 8,630.91 | 8,539.64 | 1.0054× | 3/4 | 0.9651× | 1.0160× | 0.9884× |
| CPU cache, 4,096 | Minor faults | 212,344.50 | 68,756.50 | 3.0864× | 4/4 | 3.0879× | 3.0864× | 3.0871× |
