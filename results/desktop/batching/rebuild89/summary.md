# Qwen3 partial prefix reuse at end of input

[Method](README.md) · [Rejected run](correction.json) · [Machine-readable results](captures.jsonl)

Each command reads eight requests into a window of nine. Evaluated prompt IDs
are shown for the prior server, the candidate with complete blocks, and the
candidate with partial tiles. The FP32 column counts the scores per arm.
Each row checks two ordinary candidate commands against their observed outputs.
The console links show the first twelve digits of the common output SHA-256.

| Case | Dispatch | Prior | Blocks | Partial | Generated IDs | FP32 per arm | CLI | Console |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [window](raw/bundle89-q3-window-9.json.gz) | Automatic | 8,708 | 3,332 | 3,332 | 64 | 9,723,904 | 2 | [f8aaae5de5d5](raw/bundle89-q3-window-9.log) |
| [fields](raw/bundle89-q3-fields-9.json.gz) | Automatic | 3,928 | 1,368 | 1,160 | 37 | 5,621,632 | 2 | [ac7c7d5c0433](raw/bundle89-q3-fields-9.log) |
| [chat](raw/bundle89-q3-chat-9.json.gz) | Automatic | 3,888 | 2,352 | 1,424 | 40 | 6,077,440 | 2 | [2b79f5eedef3](raw/bundle89-q3-chat-9.log) |
| [raw](raw/bundle89-q3-raw-9.json.gz) | Automatic | 3,792 | 2,256 | 1,344 | 64 | 9,723,904 | 2 | [b5f8b4886191](raw/bundle89-q3-raw-9.log) |
| [window](raw/bundle89-q3-window-9-avx2.json.gz) | AVX2 restriction | 8,708 | 3,332 | 3,332 | 64 | 9,723,904 | 2 | [f8aaae5de5d5](raw/bundle89-q3-window-9-avx2.log) |
| [fields](raw/bundle89-q3-fields-9-avx2.json.gz) | AVX2 restriction | 3,928 | 1,368 | 1,160 | 37 | 5,621,632 | 2 | [ac7c7d5c0433](raw/bundle89-q3-fields-9-avx2.log) |
| [chat](raw/bundle89-q3-chat-9-avx2.json.gz) | AVX2 restriction | 3,888 | 2,352 | 1,424 | 40 | 6,077,440 | 2 | [2b79f5eedef3](raw/bundle89-q3-chat-9-avx2.log) |
| [raw](raw/bundle89-q3-raw-9-avx2.json.gz) | AVX2 restriction | 3,792 | 2,256 | 1,344 | 64 | 9,723,904 | 2 | [b5f8b4886191](raw/bundle89-q3-raw-9-avx2.log) |
