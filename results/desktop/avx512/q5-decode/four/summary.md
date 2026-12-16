# Four mapped Q5_K rows per activation

[Method](README.md) · [Build](build.json) · [Statistics](captures.json) · [Native checks](native.log)

A runs the existing single-row code. B requests groups of four rows. Each check compares the two settings under the same CPU dispatch. Counts include the warm-up and describe one setting. The last column counts B’s first-use marker. AVX2 must leave it at zero. These are fixed-length requests with EOS ignored. The checks include 16 warm-up tokens and 112 measured tokens.

| Model | CPU path | Console | Requests | Prompt IDs | Output IDs | EOS | FP32 scores | x4 marker |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| danube3-0.5b-q5 | [Automatic](raw/gemv301-danube-check.json.gz) | [Log](raw/gemv301-danube-check.log.gz) | 3 | 368 | 128 | 0 | 4,096,000 | 1 |
| qwen2.5-1.5b-q5 | [Automatic](raw/gemv301-q2-check.json.gz) | [Log](raw/gemv301-q2-check.log.gz) | 3 | 386 | 128 | 0 | 19,447,808 | 1 |
| danube3-0.5b-q5 | [AVX2](raw/gemv301-danube-avx2.json.gz) | [Log](raw/gemv301-danube-avx2.log.gz) | 3 | 368 | 128 | 0 | 4,096,000 | 0 |
| qwen2.5-1.5b-q5 | [AVX2](raw/gemv301-q2-avx2.json.gz) | [Log](raw/gemv301-q2-avx2.log.gz) | 3 | 386 | 128 | 0 | 19,447,808 | 0 |
