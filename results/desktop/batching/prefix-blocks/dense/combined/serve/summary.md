# Complete prompt blocks on mapped Qwen models

[Method](README.md) · [Native build](../build.json) · [Captures](captures.json)

Three questions share one document. Each score run compares fresh prefill, block-aware recomputation and reuse. Input IDs, all pre-sampling scores, generated IDs and text agreed within each CPU setting. Counts include the first, uncached request.

| Model | CPU | Prompt IDs | Evaluated with reuse | Reused | FP32 values per path |
| --- | --- | ---: | ---: | ---: | ---: |
| [qwen2.5-1.5b](raw/dense98-q2-check.json.gz) · [Log](raw/dense98-q2-check.log.gz) | Automatic | 2,225 | 1,201 | 1,024 | 1,823,232 |
| [qwen2.5-1.5b](raw/dense98-q2-avx2-check.json.gz) · [Log](raw/dense98-q2-avx2-check.log.gz) | AVX2 | 2,225 | 1,201 | 1,024 | 1,823,232 |
| [qwen3-4b](raw/dense98-q4-check.json.gz) · [Log](raw/dense98-q4-check.log.gz) | Automatic | 2,225 | 1,201 | 1,024 | 1,823,232 |
| [qwen3-4b](raw/dense98-q4-avx2-check.json.gz) · [Log](raw/dense98-q4-avx2-check.log.gz) | AVX2 | 2,225 | 1,201 | 1,024 | 1,823,232 |

## Four paired rounds

Queue time starts on a running server. Each arm includes the initial prompt and all three responses. Times in seconds are separate medians. Ratios divide recomputation by reuse within each pair. Larger values favor reuse.

| Model | Recompute s | Reuse s | Median ratio | Reuse wins | Recompute first | Reuse first | Follow-up first-token ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [qwen2.5-1.5b](raw/dense98-q2-time.json.gz) · [Log](raw/dense98-q2-time.log.gz) | 11.229 | 6.296 | 1.780× | 4/4 | 1.872× | 1.720× | 2.795× |
| [qwen3-4b](raw/dense98-q4-time.json.gz) · [Log](raw/dense98-q4-time.log.gz) | 29.860 | 18.337 | 1.621× | 4/4 | 1.621× | 1.661× | 2.725× |
