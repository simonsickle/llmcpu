# Q8_0 prefetch on Qwen3 0.6B with three CPU workers

[Method](README.md) · [All ratios](captures.json) · [Native checks](native.log) · [Build](build.json)

All four settings matched on prompt and output IDs, answer text and vocabulary score digests within each check. Counts include the arithmetic warm-up and describe one setting. The last three columns count servers reporting a repacked buffer, the Q8_0 matrix-vector kernel or one of the three experimental loops.

| Weight option | Check | Log | Prompt IDs | Generated IDs | FP32 scores | Repacked | Q8_0 | Experimental |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mapped | [Automatic](raw/hint206-mapped-check.json.gz) | [Log](raw/hint206-mapped-check.log.gz) | 335 | 130 | 19,751,680 | 0/4 | 4/4 | 3/4 |
| repack | [Automatic](raw/hint206-repack-check.json.gz) | [Log](raw/hint206-repack-check.log.gz) | 335 | 130 | 19,751,680 | 0/4 | 4/4 | 3/4 |
| mapped | [AVX2](raw/hint206-mapped-avx2.json.gz) | [Log](raw/hint206-mapped-avx2.log.gz) | 335 | 130 | 19,751,680 | 0/4 | 4/4 | 0/4 |
| repack | [AVX2](raw/hint206-repack-avx2.json.gz) | [Log](raw/hint206-repack-avx2.log.gz) | 335 | 130 | 19,751,680 | 0/4 | 4/4 | 0/4 |
