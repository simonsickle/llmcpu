# Chat with a shared staff directory

[Method](README.md) · [Deployment](launch.sha256) · [Capture identities](captures.json)

Each mode received four questions in input order. The two complete JSON Lines outputs matched byte for byte on each model. The second lookup reused whole blocks. Neither the unrelated question nor the repeated first question following it earned cache credit.

| Model | Prompt IDs | Evaluated with reuse | Reused | Exact field answers |
| --- | ---: | ---: | ---: | ---: |
| [qwen2.5-1.5b](raw/chat103-q2-check.json.gz) · [Log](raw/chat103-q2-check.log.gz) | 2,351 | 1,839 | 512 | 4/4 |
| [qwen3-4b](raw/chat103-q4-check.json.gz) · [Log](raw/chat103-q4-check.log.gz) | 2,267 | 1,755 | 512 | 4/4 |

The answer column counts matches to Paris, Vancouver, 4 and Paris after removing surrounding whitespace. A factual error in both modes still counts as an error. Output identity uses the full command output including spacing. A zero in the ID column means the server omitted output token IDs for a chat completion. The comparison still checks the generation count and stop reason.

| Model | Request | Input IDs | Cached | Stop | Output IDs reported | Reply |
| --- | --- | ---: | ---: | --- | ---: | --- |
| qwen2.5-1.5b | Amina | 770 | 0 | eos | 0 | <code>&quot;Paris&quot;</code> |
| qwen2.5-1.5b | Clara | 769 | 512 | eos | 0 | <code>&quot;Vancouver&quot;</code> |
| qwen2.5-1.5b | short | 42 | 0 | eos | 0 | <code>&quot;4&quot;</code> |
| qwen2.5-1.5b | repeat | 770 | 0 | eos | 0 | <code>&quot;Paris&quot;</code> |
| qwen3-4b | Amina | 749 | 0 | eos | 0 | <code>&quot;Paris&quot;</code> |
| qwen3-4b | Clara | 748 | 512 | eos | 0 | <code>&quot;Vancouver&quot;</code> |
| qwen3-4b | short | 21 | 0 | eos | 0 | <code>&quot;4&quot;</code> |
| qwen3-4b | repeat | 749 | 0 | eos | 0 | <code>&quot;Paris&quot;</code> |
