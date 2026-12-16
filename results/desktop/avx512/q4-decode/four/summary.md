# Four mapped Q4_K rows per activation

[Method](README.md) · [Build](build.json) · [Statistics](captures.json) · [Native checks](native.log)

A runs the existing single-row code. B requests groups of four rows. Each check compares the two settings under the same CPU dispatch. Counts include the warm-up and describe one setting. The last column counts B’s first-use marker. AVX2 must leave it at zero.

| Model | CPU path | Console | Requests | Prompt IDs | Output IDs | EOS | FP32 scores | x4 marker |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen2.5-1.5b | [Automatic](raw/gemv131-q2-check.json.gz) | [Log](raw/gemv131-q2-check.log.gz) | 3 | 386 | 114 | 1 | 17,320,704 | 1 |
| qwen2.5-1.5b | [AVX2](raw/gemv131-q2-avx2.json.gz) | [Log](raw/gemv131-q2-avx2.log.gz) | 2 | 91 | 50 | 1 | 7,596,800 | 0 |
| qwen3-4b | [Automatic](raw/gemv131-q3-check.json.gz) | [Log](raw/gemv131-q3-check.log.gz) | 3 | 323 | 114 | 1 | 17,320,704 | 1 |
| qwen3-4b | [AVX2](raw/gemv131-q3-avx2.json.gz) | [Log](raw/gemv131-q3-avx2.log.gz) | 2 | 49 | 50 | 1 | 7,596,800 | 0 |
