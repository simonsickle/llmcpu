# Reading the six-branch directory in ordinary chat

[Results](summary.md) · [Capture hashes](captures.json) · [Build and command source](../launch.sha256)

The [4,096-position comparison](../summary.md) checks all vocabulary scores at fixed output lengths. This follow-up uses the same two Q4_K_M models and the same mapped CPU server for ordinary chat, with up to 16 generated tokens and natural stopping enabled. Startup, prompt evaluation and decoding times are outside this comparison.

The [driver](chat.py) uses the [six-branch directory](../longdense.py) built from the [fictional staff table](../../../../../document-alignment/staff.csv). It removes the trailing raw completion cue so each question ends at the question mark. Both commands receive exactly the same JSON Lines input. Three workers use Linux CPUs 0, 2 and 4.

| Model | First command | Second command |
| --- | --- | --- |
| Qwen2.5 1.5B | `--recompute-prefix` | `--reuse-prefix` |
| Qwen3 4B | `--recompute-prefix` | `--reuse-prefix --tuned-ops` |

Each command starts a fresh instance of the [JSON Lines client](../../../../../../../scripts/batch_prompts.py). The [body observer](../../combined/chat/observe.py) copies the template, tokenizer and completion exchanges. A second observation at server shutdown copies the attention messages from the launcher. The Qwen3 reuse command must report AVX-512 tiled attention, key packing, uniform masks, paired decoding, four queries per key head and prefetch. Other commands must report none of those operations.

The [offline checker](collect.py) verifies the two launches for each model. Every rendered prompt, prompt ID, output line, stop reason and worker configuration must match across commands. The public client normally returns generated token counts and text. When the server sends token IDs as well, those are checked too. The expected cache credit is the number of complete 256-token blocks in the common prefix of consecutive prompts, leaving the last ID of each prompt to be evaluated. Answers are excluded.

The grader strips surrounding whitespace and checks the city for Amina East (Paris), desk for Willem Hill (R201) and team for Clara Lake (Kite). Agreement, factual accuracy and reaching EOS are separate checks. A matching mistake counts against accuracy.

## Verify offline

Use Python 3.11 or later from the project root. Add `--complete` to require both models and `--require-eos` to require natural stops for every reply.

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/dense/long/chat
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_chat.py" --pins "$d/../launch.sha256" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on the capture host

Set `s` to the [recorded 4,096-position source tree](../README.md#repeat-on-linux) with the original executable, both GGUFs, and the same CPU placement. The driver checks the precise digests. Separate compiler builds can produce different executable hashes.

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/dense/long/chat
pins=$d/../launch.sha256
w=$(mktemp -d)
python3 -BS "$d/chat.py" preflight --source "$s" --pins "$pins"
for alias in qwen2.5-1.5b qwen3-4b; do
    taskset -c 0,2,4 python3 -BS "$d/chat.py" check --source "$s" --model "$alias" \
        --pins "$pins" --out "$w/$alias.json"
    python3 -BS "$d/chat.py" audit --pins "$pins" --out "$w/$alias.json"
done
~~~
