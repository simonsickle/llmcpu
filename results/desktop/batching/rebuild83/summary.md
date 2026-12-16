# Combined CPU launcher verification

[Method](README.md) · [Build identities](build.json) · [Machine-readable captures](captures.jsonl)

Each row compares the same model, weight layout, CPU feature settings and input IDs.
The FP32 count is per arm, including the first sampled token on every request.
The CLI column counts unmodified launcher processes whose entire JSONL stdout
matched their own score-instrumented run. Each process answers the same full queue.
The old server is the score reference. It uses direct, uncached replay for long
contexts and GPT-OSS, which the prior queue did not support.

Evaluated prompt IDs are shown in arm order. **P** is the prior server,
**F** is the combined server with recomputation, **B** uses full blocks, **T**
adds aligned partial tiles. **1**, **4** and **8** are short queue slot counts.
The final column links the command log. Its label is the first 12 hexadecimal
digits of the shared SHA-256 of the launcher output. No generated text is included.

| Evidence | Dispatch | Requests | Generated IDs | FP32 per arm | CLI | Evaluated prompt IDs | Output SHA-256 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| [qwen3-0.6b · smoke · 1](raw/bundle83-smoke.json.gz) | Automatic | 2 | 6 | 911,616 | 2 | P 449, B 449, T 289 | [a4b4d960438f](raw/bundle83-smoke.log) |
| [qwen3-0.6b · fields · 8](raw/bundle83-q3-fields-8.json.gz) | Automatic | 8 | 37 | 5,621,632 | 2 | P 3,928, B 1,368, T 1,160 | [ac7c7d5c0433](raw/bundle83-q3-fields-8.log) |
| [qwen3-0.6b · fields · 9](raw/bundle83-q3-fields-9.json.gz) | Automatic | 8 | 37 | 5,621,632 | 2 | P 3,928, B 1,368, T 1,160 | [ac7c7d5c0433](raw/bundle83-q3-fields-9.log) |
| [qwen2.5-1.5b · queue · 1](raw/bundle83-q25-queue-1.json.gz) | Automatic | 11 | 88 | 13,370,368 | 2 | P 410, 1 410, 4 410 | [b03cc20b3c45](raw/bundle83-q25-queue-1.log) |
| [gpt-oss-20b · final · 1](raw/bundle83-oss-final-1.json.gz) | Automatic | 2 | 3 | 603,264 | 2 | P 194, F 194, B 194 | [0eb25234eaaf](raw/bundle83-oss-final-1.log) |
| [gpt-oss-20b · directory · 1](raw/bundle83-oss-directory-1.json.gz) | Automatic | 5 | 40 | 8,043,520 | 2 | P 2,790, F 2,790, B 742 | [1062d6798aab](raw/bundle83-oss-directory-1.log) |
| [granite-moe · window · 8](raw/bundle83-granite-window-8.json.gz) | Automatic | 8 | 61 | 2,998,455 | 1 | P 9,606, B 4,486 | [1e5bd294ced8](raw/bundle83-granite-window-8.log) |
| [qwen3-0.6b · window · 8](raw/bundle83-q3-window-8.json.gz) | Automatic | 8 | 64 | 9,723,904 | 2 | P 8,708, B 3,588, T 3,588 | [f8aaae5de5d5](raw/bundle83-q3-window-8.log) |
| [granite-moe · window · 9](raw/bundle83-granite-window-9.json.gz) | Automatic | 8 | 61 | 2,998,455 | 1 | P 9,606, B 4,230 | [1e5bd294ced8](raw/bundle83-granite-window-9.log) |
| [qwen3-0.6b · raw · 1](raw/bundle83-q3-raw-1.json.gz) | Automatic | 8 | 64 | 9,723,904 | 2 | P 3,792, B 2,256, T 1,344 | [2f1bb09271ea](raw/bundle83-q3-raw-1.log) |
| [qwen3-0.6b · chat · 1](raw/bundle83-q3-chat-1.json.gz) | Automatic | 8 | 40 | 6,077,440 | 2 | P 3,888, B 2,352, T 1,424 | [aca68fda325c](raw/bundle83-q3-chat-1.log) |
| [qwen3-0.6b · fields · 1](raw/bundle83-q3-fields-1.json.gz) | Automatic | 8 | 37 | 5,621,632 | 2 | P 3,928, B 1,368, T 1,176 | [08c578aafdd6](raw/bundle83-q3-fields-1.log) |
| [qwen3-0.6b · raw · 8](raw/bundle83-q3-raw-8.json.gz) | Automatic | 8 | 64 | 9,723,904 | 2 | P 3,792, B 2,256, T 1,344 | [b5f8b4886191](raw/bundle83-q3-raw-8.log) |
| [qwen3-0.6b · chat · 8](raw/bundle83-q3-chat-8.json.gz) | Automatic | 8 | 40 | 6,077,440 | 2 | P 3,888, B 2,352, T 1,424 | [2b79f5eedef3](raw/bundle83-q3-chat-8.log) |
| [granite-moe · long4096 · 1](raw/bundle83-granite-long4096-1.json.gz) | Automatic | 3 | 23 | 1,130,565 | 2 | P 9,559, F 9,559, B 3,415 | [62eb744e7215](raw/bundle83-granite-long4096-1.log) |
| [qwen3-0.6b · long4096 · 1](raw/bundle83-q3-long4096-1.json.gz) | Automatic | 3 | 24 | 3,646,464 | 2 | P 8,561, F 8,561, B 2,929 | [bd40b9790f7d](raw/bundle83-q3-long4096-1.log) |
| [granite-moe · window · 9](raw/bundle83-granite-window-9-avx2.json.gz) | AVX2 restriction | 8 | 61 | 2,998,455 | 1 | P 9,606, B 4,230 | [1e5bd294ced8](raw/bundle83-granite-window-9-avx2.log) |
| [gpt-oss-20b · final · 1](raw/bundle83-oss-final-1-avx2.json.gz) | AVX2 restriction | 2 | 3 | 603,264 | 2 | P 194, F 194, B 194 | [0eb25234eaaf](raw/bundle83-oss-final-1-avx2.log) |
| [qwen3-0.6b · long8192 · 1](raw/bundle83-q3-long8192-1.json.gz) | Automatic | 3 | 24 | 3,646,464 | 2 | P 14,897, F 14,897, B 5,169 | [f4861cc4d3e9](raw/bundle83-q3-long8192-1.log) |
