# Qwen3 partial-prefix CLI checks

The serial schedule keeps the two directories grouped. Window runs interleave them on input, group work within eight rows and restore output order. The block and partial columns count evaluated prompt IDs. Exact answers compare the full visible response with the requested value.

| Task | Schedule | Blocks | Partial | Saved | Outputs | FP32 per arm | Exact | Console |
|---|---|---:|---:|---:|---:|---:|---:|---|
| [chat](raw/partialcli70-chat.json.gz) | Serial | 2,352 | 1,424 | 928 | 40 | 6,077,440 | 2/8 | [Log](raw/partialcli70-chat.log) |
| [chat](raw/partialcli70-chat-window.json.gz) | Window | 2,352 | 1,424 | 928 | 40 | 6,077,440 | 2/8 | [Log](raw/partialcli70-chat-window.log) |
| [fields](raw/partialcli70-fields.json.gz) | Serial | 1,368 | 1,176 | 192 | 37 | 5,621,632 | 2/8 | [Log](raw/partialcli70-fields.log) |
| [fields](raw/partialcli70-fields-window.json.gz) | Window | 1,368 | 1,160 | 208 | 37 | 5,621,632 | 2/8 | [Log](raw/partialcli70-fields-window.log) |
| [raw](raw/partialcli70-raw.json.gz) | Serial | 2,256 | 1,344 | 912 | 64 | 9,723,904 | 0/8 | [Log](raw/partialcli70-raw.log) |
| [raw](raw/partialcli70-raw-window.json.gz) | Window | 2,256 | 1,344 | 912 | 64 | 9,723,904 | 0/8 | [Log](raw/partialcli70-raw-window.log) |
