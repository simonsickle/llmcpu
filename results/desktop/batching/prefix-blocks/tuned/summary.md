# Qwen3 shared documents with tuned CPU attention

[Method](README.md) · [Full statistics](captures.json) · [Launcher patch](release.patch.gz) · [Launch manifest](launch.sha256)

Both settings reuse complete blocks in one mapped slot. A uses ordinary attention. B requests tuned attention. Each row covers three questions per setting. The first question has no cached input.

| Check | Log | Model | Context | Input IDs | Reused | Evaluated | Output IDs | FP32 scores per setting |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/batch110-2048-check.json.gz) | [Log](raw/batch110-2048-check.log.gz) | qwen3-4b | 2,048 | 2,225 | 1,024 | 1,201 | 12 | 1,823,232 |
| [AVX2](raw/batch110-2048-avx2.json.gz) | [Log](raw/batch110-2048-avx2.log.gz) | qwen3-4b | 2,048 | 2,225 | 1,024 | 1,201 | 12 | 1,823,232 |
| [Automatic](raw/batch110-4096-check.json.gz) | [Log](raw/batch110-4096-check.log.gz) | qwen3-0.6b | 4,096 | 8,561 | 5,632 | 2,929 | 24 | 3,646,464 |
| [AVX2](raw/batch110-4096-avx2.json.gz) | [Log](raw/batch110-4096-avx2.log.gz) | qwen3-0.6b | 4,096 | 8,561 | 5,632 | 2,929 | 24 | 3,646,464 |
| [Automatic](raw/batch110-8192-check.json.gz) | [Log](raw/batch110-8192-check.log.gz) | qwen3-0.6b | 8,192 | 14,897 | 9,728 | 5,169 | 24 | 3,646,464 |
| [AVX2](raw/batch110-8192-avx2.json.gz) | [Log](raw/batch110-8192-avx2.log.gz) | qwen3-0.6b | 8,192 | 14,897 | 9,728 | 5,169 | 24 | 3,646,464 |

Each check compares prompt work, output IDs and score digests within one CPU setting.
At 2,048 positions the automatic and AVX2 trajectories matched.
At 4,096 positions the automatic and AVX2 trajectories matched.
At 8,192 positions the automatic and AVX2 trajectories matched.

| Model | Context | Tuned operations observed with automatic CPU selection |
| --- | ---: | --- |
| qwen3-4b | 2,048 | products, transpose, masks |
| qwen3-0.6b | 4,096 | products, transpose, masks, paired, prefetch |
| qwen3-0.6b | 8,192 | products, transpose, masks, paired, prefetch, long |

## qwen3-4b at 2,048 positions

[Raw timings](raw/batch110-2048-time.json.gz) · [Log](raw/batch110-2048-time.log.gz)

Times are separate medians in milliseconds. Ratios divide A's time by B's. Above one favors B. AB and BA show the paired medians in each order. Overall divides the sums of the four intervals.

| Interval | A ms | B ms | Median paired | B wins | AB | BA | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete queue | 21,682.06 | 20,130.74 | 1.1056× | 4/4 | 1.1033× | 1.1056× | 1.1048× |
| First question to first token | 12,144.31 | 11,094.80 | 1.0985× | 4/4 | 1.0985× | 1.1214× | 1.1079× |
| Two follow-up waits to first token, summed | 8,608.32 | 7,856.97 | 1.0922× | 4/4 | 1.1369× | 1.0922× | 1.1140× |
| Server prompt processing, summed | 20,480.15 | 19,043.85 | 1.1077× | 4/4 | 1.1126× | 1.1077× | 1.1103× |

## qwen3-0.6b at 4,096 positions

[Raw timings](raw/batch110-4096-time.json.gz) · [Log](raw/batch110-4096-time.log.gz)

Times are separate medians in milliseconds. Ratios divide A's time by B's. Above one favors B. AB and BA show the paired medians in each order. Overall divides the sums of the four intervals.

| Interval | A ms | B ms | Median paired | B wins | AB | BA | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete queue | 25,874.01 | 19,381.25 | 1.3092× | 4/4 | 1.3252× | 1.2678× | 1.2928× |
| First question to first token | 21,946.05 | 15,678.98 | 1.3762× | 4/4 | 1.3762× | 1.3294× | 1.3475× |
| Two follow-up waits to first token, summed | 2,489.88 | 2,579.59 | 0.9394× | 1/4 | 1.0233× | 0.9246× | 0.9727× |
| Server prompt processing, summed | 24,425.67 | 18,326.24 | 1.3151× | 4/4 | 1.3276× | 1.2709× | 1.2958× |

## qwen3-0.6b at 8,192 positions

[Raw timings](raw/batch110-8192-time.json.gz) · [Log](raw/batch110-8192-time.log.gz)

Times are separate medians in milliseconds. Ratios divide A's time by B's. Above one favors B. AB and BA show the paired medians in each order. Overall divides the sums of the four intervals.

| Interval | A ms | B ms | Median paired | B wins | AB | BA | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete queue | 57,279.65 | 34,367.04 | 1.5990× | 4/4 | 1.5744× | 1.7071× | 1.6376× |
| First question to first token | 51,310.08 | 31,126.91 | 1.5897× | 4/4 | 1.5638× | 1.6795× | 1.6182× |
| Two follow-up waits to first token, summed | 4,215.66 | 2,145.79 | 1.9711× | 4/4 | 1.8885× | 2.1652× | 2.0308× |
| Server prompt processing, summed | 55,454.76 | 33,123.22 | 1.6082× | 4/4 | 1.5832× | 1.7126× | 1.6447× |
