# GPT-OSS command output checks

[Method](README.md) · [Byte counts and SHA-256 receipts](manifest.json) · [Score controls](../answers/summary.md)

Each line links to the original console of one separate launcher check on three prompts. The output counts and statuses come from the matching scored command. The CLI driver required the entire output stream to match, including each newline.

| Profile | Prefix | Prompt IDs each | Generated IDs each | Answers | Output bytes | Output SHA-256 prefix |
| --- | --- | ---: | ---: | --- | ---: | --- |
| [chat](raw/chat83-cli-chat-recompute.log) | recompute | 339 | 18 | 3 complete, EOS | 372 | [529be307641f](../answers/raw/chat.json.gz) |
| [chat](raw/chat83-cli-chat-reuse.log) | reuse | 339 | 18 | 3 complete, EOS | 372 | [529be307641f](../answers/raw/chat.json.gz) |
| [short](raw/chat83-cli-short-recompute.log) | recompute | 339 | 4 | 3 null, limit | 369 | [167cd844c1c3](../answers/raw/short.json.gz) |
| [short](raw/chat83-cli-short-reuse.log) | reuse | 339 | 4 | 3 null, limit | 369 | [167cd844c1c3](../answers/raw/short.json.gz) |
| [final](raw/chat83-cli-final-recompute.log) | recompute | 349 | 2 | 3 complete, EOS | 369 | [8e92575eb7d0](../answers/raw/final.json.gz) |
| [final](raw/chat83-cli-final-reuse.log) | reuse | 349 | 2 | 3 complete, EOS | 369 | [8e92575eb7d0](../answers/raw/final.json.gz) |
