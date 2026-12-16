# Automatic attention for Qwen3 0.6B chat on Linux

[Method](README.md) · [Statistics](captures.json) · [Launcher patch](release.patch.gz) · [Manifest](launch.sha256)

The plain control uses `--plain-ops`. Automatic selection omits that switch. The article check also compares `--tuned-ops`. The follow-up case includes both turns. Score counts cover one setting within each check.

| Workers | CPU path | Console | Case | Evaluated | Cached | Output IDs | FP32 scores |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| 3 | [AVX-512](raw/chat133-3-check.json.gz) | [Log](raw/chat133-3-check.log.gz) | short | 26 | 0 | 2 | 303,872 |
| 3 | [AVX-512](raw/chat133-3-check.json.gz) | [Log](raw/chat133-3-check.log.gz) | article | 2,815 | 0 | 22 | 3,342,592 |
| 3 | [AVX-512](raw/chat133-3-check.json.gz) | [Log](raw/chat133-3-check.log.gz) | follow | 2,869 | 2,811 | 25 | 3,798,400 |
| 3 | [AVX2](raw/chat133-3-avx2.json.gz) | [Log](raw/chat133-3-avx2.log.gz) | short | 26 | 0 | 2 | 303,872 |
| 3 | [AVX2](raw/chat133-3-avx2.json.gz) | [Log](raw/chat133-3-avx2.log.gz) | article | 2,815 | 0 | 22 | 3,342,592 |
| 3 | [AVX2](raw/chat133-3-avx2.json.gz) | [Log](raw/chat133-3-avx2.log.gz) | follow | 2,869 | 2,811 | 25 | 3,798,400 |
| 4 | [AVX-512](raw/chat133-4-check.json.gz) | [Log](raw/chat133-4-check.log.gz) | short | 26 | 0 | 2 | 303,872 |
| 4 | [AVX-512](raw/chat133-4-check.json.gz) | [Log](raw/chat133-4-check.log.gz) | article | 2,815 | 0 | 25 | 3,798,400 |
| 4 | [AVX-512](raw/chat133-4-check.json.gz) | [Log](raw/chat133-4-check.log.gz) | follow | 2,872 | 2,811 | 30 | 4,558,080 |
| 4 | [AVX2](raw/chat133-4-avx2.json.gz) | [Log](raw/chat133-4-avx2.log.gz) | short | 26 | 0 | 2 | 303,872 |
| 4 | [AVX2](raw/chat133-4-avx2.json.gz) | [Log](raw/chat133-4-avx2.log.gz) | article | 2,815 | 0 | 25 | 3,798,400 |
| 4 | [AVX2](raw/chat133-4-avx2.json.gz) | [Log](raw/chat133-4-avx2.log.gz) | follow | 2,872 | 2,811 | 30 | 4,558,080 |

## 3 workers

[Raw timings](raw/chat133-3-time.json.gz) · [Log](raw/chat133-3-time.log.gz)

A is plain and B is automatic. Times are separate medians. Ratios above one favor B. AB and BA split paired medians by launch order. Overall divides summed times.

| Prompt | From launch to | A ms | B ms | Paired A/B | B wins | AB | BA | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short | First answer byte | 1,241.20 | 1,488.76 | 0.9904× | 2/4 | 0.9023× | 0.9904× | 0.9082× |
| short | Process exit | 1,409.47 | 1,777.99 | 1.0001× | 2/4 | 0.7774× | 1.0001× | 0.8722× |
| article | First answer byte | 19,035.40 | 15,749.23 | 1.2085× | 4/4 | 1.2399× | 1.1810× | 1.2054× |
| article | Process exit | 20,454.77 | 17,179.58 | 1.1906× | 4/4 | 1.2437× | 1.1583× | 1.1954× |

## 4 workers

[Raw timings](raw/chat133-4-time.json.gz) · [Log](raw/chat133-4-time.log.gz)

A is plain and B is automatic. Times are separate medians. Ratios above one favor B. AB and BA split paired medians by launch order. Overall divides summed times.

| Prompt | From launch to | A ms | B ms | Paired A/B | B wins | AB | BA | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short | First answer byte | 1,102.55 | 876.76 | 1.4582× | 2/4 | 0.5860× | 2.7362× | 1.1606× |
| short | Process exit | 1,288.63 | 976.45 | 1.4640× | 2/4 | 0.6539× | 2.5068× | 1.1927× |
| article | First answer byte | 14,400.98 | 12,104.95 | 1.2538× | 4/4 | 1.2538× | 1.1963× | 1.2198× |
| article | Process exit | 15,729.54 | 13,167.90 | 1.2583× | 4/4 | 1.2583× | 1.2015× | 1.2230× |
