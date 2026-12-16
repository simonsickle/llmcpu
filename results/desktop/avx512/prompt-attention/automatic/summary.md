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
