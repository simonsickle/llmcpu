# Combining Q4_K and Q6_K singleton kernels

[Method](README.md) · [Build](build.json) · [All ratios](captures.json) · [Q4_K checks](q4.log) · [Q6_K checks](native.log)

The same binary runs four settings. A uses the original rows, B groups Q4_K rows, C groups Q6_K rows and D enables both. The score checks include the arithmetic warm-up. Counts describe one setting. All four must match the earlier single-row score trace on that CPU path.

| Model | CPU path | Console | Requests | Prompt IDs | Output IDs | EOS | FP32 per setting |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| qwen2.5-1.5b | [Automatic](raw/gemv134-q2-check.json.gz) | [Log](raw/gemv134-q2-check.log.gz) | 3 | 386 | 114 | 1 | 17,320,704 |
| qwen2.5-1.5b | [AVX2](raw/gemv134-q2-avx2.json.gz) | [Log](raw/gemv134-q2-avx2.log.gz) | 2 | 91 | 50 | 1 | 7,596,800 |
| qwen3-4b | [Automatic](raw/gemv134-q3-check.json.gz) | [Log](raw/gemv134-q3-check.log.gz) | 3 | 323 | 114 | 1 | 17,320,704 |
| qwen3-4b | [AVX2](raw/gemv134-q3-avx2.json.gz) | [Log](raw/gemv134-q3-avx2.log.gz) | 2 | 49 | 50 | 1 | 7,596,800 |
