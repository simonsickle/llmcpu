# Selecting directory rows before inference

[Method](README.md) · [Statistics and answers](captures.json) · [New files](release.patch.gz) · [Launch hashes](launch.sha256)

The full and selected commands ask the same three questions. Only the amount of source text changes. Both commands enable prefix reuse. The extra set contains twelve other lookups using selected rows only.

| Model | Command | Prompt IDs | Generated IDs | Exact answers | Natural stops | Log |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| qwen2.5-1.5b | Full | 6,533 | 10 | 1/3 | 3/3 | [Report](raw/focus143-q2-check.json.gz) · [Console](raw/focus143-q2-check.log.gz) |
| qwen2.5-1.5b | Selected | 243 | 10 | 3/3 | 3/3 | [Report](raw/focus143-q2-check.json.gz) · [Console](raw/focus143-q2-check.log.gz) |
| qwen2.5-1.5b | Selected, extra questions | 961 | 48 | 9/12 | 12/12 | [Report](raw/focus143-q2-check.json.gz) · [Console](raw/focus143-q2-check.log.gz) |

Prompt IDs include cache hits. Each answer is compared with the exact requested CSV value after trimming outer whitespace. A changed prompt can change the generated answer or its length. This test makes no score equivalence claim.

## Answers to the original questions

| Model | Question | CSV value | Full | Selected |
| --- | --- | --- | --- | --- |
| qwen2.5-1.5b | What is the city for Amina East? | <code>Paris</code> | <code>Paris</code> | <code>Paris</code> |
| qwen2.5-1.5b | What is the desk for Willem Hill? | <code>R201</code> | <code>R117</code> | <code>R201</code> |
| qwen2.5-1.5b | What is the team for Clara Lake? | <code>Kite</code> | <code>Cedar</code> | <code>Kite</code> |
