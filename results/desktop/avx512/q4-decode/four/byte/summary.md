# Byte dot products in the four-row Q4_K decoder

[Method](README.md) · [Build](build.json) · [Statistics](captures.json) · [Native checks](native.log)

Both settings request four rows at a time. A uses the earlier multiply-add loop. B requests byte dot products. The marker counts use of the new loop. EOS is ignored for fixed-length work. Counts include 16 warm-up tokens and 112 measured tokens. Each check compares the two settings under the same CPU dispatch. Counts include the warm-up and describe one setting. The last column counts B’s first-use marker. AVX2 must leave it at zero.

| Model | CPU path | Console | Requests | Prompt IDs | Output IDs | EOS | FP32 scores | Byte-dot marker |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen2.5-1.5b | [Automatic](raw/dot302-q2-check.json.gz) | [Log](raw/dot302-q2-check.log.gz) | 3 | 386 | 128 | 0 | 19,447,808 | 1 |
| qwen3-4b | [Automatic](raw/dot302-q3-check.json.gz) | [Log](raw/dot302-q3-check.log.gz) | 3 | 323 | 128 | 0 | 19,447,808 | 1 |
| qwen2.5-1.5b | [AVX2](raw/dot302-q2-avx2.json.gz) | [Log](raw/dot302-q2-avx2.log.gz) | 3 | 386 | 128 | 0 | 19,447,808 | 0 |
| qwen3-4b | [AVX2](raw/dot302-q3-avx2.json.gz) | [Log](raw/dot302-q3-avx2.log.gz) | 3 | 323 | 128 | 0 | 19,447,808 | 0 |
