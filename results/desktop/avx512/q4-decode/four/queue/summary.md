# Fixed and queued rows for a single mapped Q4_K input

[Method](README.md) · [All pairs](captures.json) · [Native checks](native.log) · [Build](build.json)

A uses fixed strips. B asks workers to take additional strips from a shared queue. Both request the same four-row dot products. Counts cover one setting, including the warm-up. The marker columns list first uses on A and B. Each CPU path must match its own [earlier score checks](../summary.md).

| Model | CPU path | Console | Prompt IDs | Output IDs | FP32 scores | Four rows A/B | Queue A/B |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| qwen2.5-1.5b | [Automatic](raw/work150-q2-check.json.gz) | [Log](raw/work150-q2-check.log.gz) | 386 | 114 | 17,320,704 | 1/1 | 0/1 |
| qwen2.5-1.5b | [AVX2](raw/work150-q2-avx2.json.gz) | [Log](raw/work150-q2-avx2.log.gz) | 91 | 50 | 7,596,800 | 0/0 | 0/0 |
| qwen3-4b | [Automatic](raw/work150-q3-check.json.gz) | [Log](raw/work150-q3-check.log.gz) | 323 | 114 | 17,320,704 | 1/1 | 0/1 |
| qwen3-4b | [AVX2](raw/work150-q3-avx2.json.gz) | [Log](raw/work150-q3-avx2.log.gz) | 49 | 50 | 7,596,800 | 0/0 | 0/0 |
