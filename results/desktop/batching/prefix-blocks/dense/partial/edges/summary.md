# Dense prefix boundary checks

[Method](README.md) · [Statistics](captures.json) · [Launch manifest](launch.sha256)

Each model and CPU setting compares partial reuse with recomputation on the same inputs. Changed rows count differing full vocabulary digests. The same-history column counts those differences only where the preceding generated IDs still match.

| Model | Dispatch | Result | FP32 scores per arm | Changed rows | Same history | Changed IDs | Changed texts | Evidence |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| qwen2.5-1.5b | Automatic | pass | 2,430,976 | 0/16 | 0/16 | 0/16 | 0/8 | [Data](raw/edges117-q2-check.json.gz) · [Log](raw/edges117-q2-check.log.gz) |
| qwen2.5-1.5b | AVX2 | pass | 2,430,976 | 0/16 | 0/16 | 0/16 | 0/8 | [Data](raw/edges117-q2-avx2.json.gz) · [Log](raw/edges117-q2-avx2.log.gz) |
| qwen3-4b | Automatic | pass | 2,430,976 | 0/16 | 0/16 | 0/16 | 0/8 | [Data](raw/edges117-q3-check.json.gz) · [Log](raw/edges117-q3-check.log.gz) |
| qwen3-4b | AVX2 | pass | 2,430,976 | 0/16 | 0/16 | 0/16 | 0/8 | [Data](raw/edges117-q3-avx2.json.gz) · [Log](raw/edges117-q3-avx2.log.gz) |
