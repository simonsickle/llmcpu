# Complete prompt blocks on mapped Qwen models

[Method](README.md) · [Native build](../build.json) · [Captures](captures.json)

Three questions share one document. Each score run compares fresh prefill, block-aware recomputation and reuse. Input IDs, all pre-sampling scores, generated IDs and text agreed within each CPU setting. Counts include the first, uncached request.

| Model | CPU | Prompt IDs | Evaluated with reuse | Reused | FP32 values per path |
| --- | --- | ---: | ---: | ---: | ---: |
| [qwen2.5-1.5b](raw/dense98-q2-check.json.gz) · [Log](raw/dense98-q2-check.log.gz) | Automatic | 2,225 | 1,201 | 1,024 | 1,823,232 |
| [qwen2.5-1.5b](raw/dense98-q2-avx2-check.json.gz) · [Log](raw/dense98-q2-avx2-check.log.gz) | AVX2 | 2,225 | 1,201 | 1,024 | 1,823,232 |
| [qwen3-4b](raw/dense98-q4-check.json.gz) · [Log](raw/dense98-q4-check.log.gz) | Automatic | 2,225 | 1,201 | 1,024 | 1,823,232 |
| [qwen3-4b](raw/dense98-q4-avx2-check.json.gz) · [Log](raw/dense98-q4-avx2-check.log.gz) | AVX2 | 2,225 | 1,201 | 1,024 | 1,823,232 |
