# GPT-OSS 20B final answer checks

[Method](README.md) · [Input and build identities](manifest.json) · [Staged source](release.patch.gz)

Each row covers three arithmetic prompts on each of two fresh servers. One recomputed every prompt and one reused eligible blocks. Each position compares all 201,088 FP32 scores with the matching earlier template. Prompt tokens count all three questions together.

| Profile | Prompt IDs processed, fresh | With reuse | Generated | FP32 per policy | Answers | Log |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| [chat](raw/chat.json.gz) | 1,017 | 505 | 54 | 10,858,752 | 3 exact, EOS | [Console](raw/chat.log) |
| [short](raw/short.json.gz) | 1,017 | 505 | 12 | 2,413,056 | 3 null, limit | [Console](raw/short.log) |
| [final](raw/final.json.gz) | 1,047 | 535 | 6 | 1,206,528 | 3 exact, EOS | [Console](raw/final.log) |

The short control repeats the first four decisions per question of ordinary chat. It counts those decisions again. The final-channel profile changes the model input. These controls provide no throughput measurement.
