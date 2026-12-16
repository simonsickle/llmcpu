# Eight slots with indexed attention

[Method](README.md) · [Build](build.json) · [Statistics](captures.json) · [Native checks](native.log)

Each check compares the ordinary pool and the indexed pool with serial answers. Counts below describe the indexed pool, including probes in the full vocabulary score total. Separated graphs contain active slots with at least one gap.

| Model | CPU path | Console | Score rows | FP32 scores | Live refills | Separated graphs |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| qwen3-0.6b | [Automatic](raw/gap123-q3-check.json.gz) | [Log](raw/gap123-q3-check.log.gz) | 384 | 58,343,424 | 24 | 29 |
| qwen3-0.6b | [AVX2](raw/gap123-q3-avx2.json.gz) | [Log](raw/gap123-q3-avx2.log.gz) | 384 | 58,343,424 | 24 | 28 |
| granite-moe | [Automatic](raw/gap123-granite-check.json.gz) | [Log](raw/gap123-granite-check.log.gz) | 373 | 18,334,815 | 24 | 29 |
| granite-moe | [AVX2](raw/gap123-granite-avx2.json.gz) | [Log](raw/gap123-granite-avx2.log.gz) | 373 | 18,334,815 | 24 | 28 |
