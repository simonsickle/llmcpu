# Qwen3 4B string lists with target verification

[Method](README.md) · [Build](build.json) · [Raw statistics](captures.json) · [Native tests](native.log)

Each setting must match the direct command on token IDs, stop reason, text and the vocabulary score digest at every committed position within its CPU path. The clipped list deliberately stops early.

| CPU path | Log | Task | Output IDs | Scores per setting | Exact values | Strict format |
| --- | --- | --- | ---: | ---: | --- | --- |
| [AVX-512](raw/list159-check.json.gz) | [Log](raw/list159-check.log.gz) | City | 2 | 303,872 | Yes | Yes |
| [AVX-512](raw/list159-check.json.gz) | [Log](raw/list159-check.log.gz) | 24 names | 72 | 10,939,392 | Yes | No |
| [AVX-512](raw/list159-check.json.gz) | [Log](raw/list159-check.log.gz) | Reverse eight | 42 | 6,381,312 | Yes | Yes |
| [AVX-512](raw/list159-check.json.gz) | [Log](raw/list159-check.log.gz) | Clipped | 27 | 4,102,272 | No | No |
| [AVX2](raw/list159-avx2.json.gz) | [Log](raw/list159-avx2.log.gz) | City | 2 | 303,872 | Yes | Yes |
| [AVX2](raw/list159-avx2.json.gz) | [Log](raw/list159-avx2.log.gz) | 24 names | 72 | 10,939,392 | Yes | No |
| [AVX2](raw/list159-avx2.json.gz) | [Log](raw/list159-avx2.log.gz) | Reverse eight | 42 | 6,381,312 | Yes | Yes |
| [AVX2](raw/list159-avx2.json.gz) | [Log](raw/list159-avx2.log.gz) | Clipped | 27 | 4,102,272 | No | No |

The following counts cover the 24-name list. Early and wide columns count accepted tokens from those predictions. The target also evaluates one extra position per batch.

| CPU path | Setting | Accepted | Offered | Early | Wide | Largest verified batch |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AVX-512 | Direct | 0 | 0 | 0 | 0 | 1 |
| AVX-512 | Schema 15 | 60 | 60 | 0 | 0 | 16 |
| AVX-512 | Early 31 | 62 | 62 | 0 | 59 | 32 |
| AVX-512 | Early 63 | 62 | 62 | 0 | 59 | 32 |
| AVX2 | Direct | 0 | 0 | 0 | 0 | 1 |
| AVX2 | Schema 15 | 60 | 60 | 0 | 0 | 16 |
| AVX2 | Early 31 | 62 | 62 | 0 | 59 | 32 |
| AVX2 | Early 63 | 62 | 62 | 0 | 59 | 32 |

The timing gate stayed closed. At least one CPU path missed a required list or proposal check. The score comparison is complete. No speed estimate is available.
