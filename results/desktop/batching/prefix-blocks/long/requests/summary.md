# Long shared prompts on a single CPU slot

Each score run compares a fresh server, block-enabled recomputation and block reuse. The three arms matched on every prompt ID, generated ID, response text and pre-sampling FP32 score digest for the nine requests. Each arm generated 72 IDs. The [protocol](README.md) describes the directory and boundary controls.

## Directory questions

The first three requests ask for different fields of the same directory. These counts include the initial fill. The baseline recomputes every input token.

| Score run | Context | Input tokens | Reused | Evaluated with reuse | FP32 values per arm, all nine |
|---|---:|---:|---:|---:|---:|
| [granite-moe AVX-512 VNNI](raw/long64-scores-4096-granite-moe.json.gz) | 4,096 | 9,559 | 6,144 | 3,415 | 3,539,160 |
| [qwen3-0.6b AVX-512 VNNI](raw/long64-scores-4096-qwen3-0.6b.json.gz) | 4,096 | 8,561 | 5,632 | 2,929 | 10,939,392 |
| [qwen3-0.6b AVX-512 VNNI](raw/long64-scores-8192-qwen3-0.6b.json.gz) | 8,192 | 14,897 | 9,728 | 5,169 | 10,939,392 |

## Boundaries

The first continuation appends one actual generated ID to the boundary prompt. The matched answer and the last prompt token are ineligible for reuse. Repeating the longer prompt makes the full boundary block eligible.

| Normal build log | Context | Boundary | Short miss | Below | At boundary | Continuation | Repeat | At limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [granite-moe](raw/long64-scores-4096-granite-moe.log) | 4,096 | 2,048 | 0 | 0 | 1,792 | 1,792 | 2,048 | 2,048 |
| [qwen3-0.6b](raw/long64-scores-4096-qwen3-0.6b.log) | 4,096 | 2,048 | 0 | 0 | 1,792 | 1,792 | 2,048 | 2,048 |
| [qwen3-0.6b](raw/long64-scores-8192-qwen3-0.6b.log) | 8,192 | 4,096 | 0 | 0 | 3,840 | 3,840 | 4,096 | 4,096 |

The stored runs cover correctness only. No timing comparison is included.

[All measurements](summary.json) · [Report identities](manifest.json) · [Source pins](sources.json)
