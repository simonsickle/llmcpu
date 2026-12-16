# Qwen3 shared documents with tuned CPU attention

[Method](README.md) · [Full statistics](captures.json) · [Launcher patch](release.patch.gz) · [Launch manifest](launch.sha256)

Both settings reuse complete blocks in one mapped slot. A uses ordinary attention. B requests tuned attention. Each row covers three questions per setting. The first question has no cached input.

| Check | Log | Model | Context | Input IDs | Reused | Evaluated | Output IDs | FP32 scores per setting |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/batch110-2048-check.json.gz) | [Log](raw/batch110-2048-check.log.gz) | qwen3-4b | 2,048 | 2,225 | 1,024 | 1,201 | 12 | 1,823,232 |
| [AVX2](raw/batch110-2048-avx2.json.gz) | [Log](raw/batch110-2048-avx2.log.gz) | qwen3-4b | 2,048 | 2,225 | 1,024 | 1,201 | 12 | 1,823,232 |
| [Automatic](raw/batch110-4096-check.json.gz) | [Log](raw/batch110-4096-check.log.gz) | qwen3-0.6b | 4,096 | 8,561 | 5,632 | 2,929 | 24 | 3,646,464 |
| [AVX2](raw/batch110-4096-avx2.json.gz) | [Log](raw/batch110-4096-avx2.log.gz) | qwen3-0.6b | 4,096 | 8,561 | 5,632 | 2,929 | 24 | 3,646,464 |
| [Automatic](raw/batch110-8192-check.json.gz) | [Log](raw/batch110-8192-check.log.gz) | qwen3-0.6b | 8,192 | 14,897 | 9,728 | 5,169 | 24 | 3,646,464 |
| [AVX2](raw/batch110-8192-avx2.json.gz) | [Log](raw/batch110-8192-avx2.log.gz) | qwen3-0.6b | 8,192 | 14,897 | 9,728 | 5,169 | 24 | 3,646,464 |

Each check compares prompt work, output IDs and score digests within one CPU setting.
At 2,048 positions the automatic and AVX2 trajectories matched.
At 4,096 positions the automatic and AVX2 trajectories matched.
At 8,192 positions the automatic and AVX2 trajectories matched.

| Model | Context | Tuned operations observed with automatic CPU selection |
| --- | ---: | --- |
| qwen3-4b | 2,048 | products, transpose, masks |
| qwen3-0.6b | 4,096 | products, transpose, masks, paired, prefetch |
| qwen3-0.6b | 8,192 | products, transpose, masks, paired, prefetch, long |
