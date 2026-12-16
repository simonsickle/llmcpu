# Stop after the model identifies a label

[Five practice messages](demo.jsonl) · [Labels first](labels_first.log) · [Message first](message_first.log) · [Reader](message_first.py)

A support message might belong to `Billing and payments`, `Shipping and delivery` or `Account settings`. Both CPU commands constrain the model to these exact strings. The full command generates the entire label and the end token. The shorter command can stop as soon as the answer starts with `B`, `S` or `A` and return the only possible completion.

The returned `label` gives the choice. The `model_text` field preserves exactly what the model produced. Only the generated prefix counts toward the shorter command's token total. This pilot measured token counts and agreement. It did not measure wall time.

| Model | Labels first, intended choice | Tokens, full → short | Message first, intended choice | Tokens, full → short |
| --- | ---: | ---: | ---: | ---: |
| Granite | 2/5 | 16 → 7 | 5/5 | 18 → 7 |
| Qwen3 0.6B | 3/5 | 16 → 7 | 5/5 | 19 → 7 |
| Qwen2.5 1.5B | 5/5 | 18 → 7 | 5/5 | 18 → 7 |

All 30 short answers selected the same label as generating through the end token with the same grammar and prompt. In the first version the two smaller models both labeled a late package and a duplicate charge as `Account settings`. Putting the message first and changing the instruction fixed both examples. We chose that wording after seeing the first results. These five examples helped develop the prompts and cannot establish accuracy on new messages.

## Resolving ties

For printable ASCII labels, the client takes the longest common prefix of any two labels and adds one. It requests at most that many tokens. Each nonempty piece of a valid answer contributes at least one character. For example, `Account settings` and `Address changes` can require a second token. If the model chooses `Invoice` when `Invoice dispute` is also allowed, an end token resolves the tie. A partial response is expanded only when exactly one label matches. The client rejects empty, ambiguous and invalid answers.

This is a fixed-choice task. The model can still make the wrong decision or be forced to choose from inadequate options. Add a label for unclear cases when appropriate.

## Check the pilot

The [checker](check.py) reads the recorded answers, verifies the token budgets and rebuilds the original instruction from the [second client](message_first.py). Run from the repository root with Python 3.11 or later.

~~~sh
d=results/desktop/batching/labels/pilot
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/check.py"
~~~

The pilot used the [GPT-OSS rewind build](../../prefix-blocks/gpt-oss/extended/README.md) for its pinned CPU server and Python imports. The server SHA-256 starts with `48b7c02574a51d19`. These three models used one mapped 512-position slot, three workers and no prompt reuse. The server restarted between modes. The messages came from a file. The label list and text were identical across modes for each prompt version.

To repeat with that source and its model files, set `s` to the absolute path to the reconstructed checkout. Install the three GGUFs named below. The [Linux build instructions](../../../../../DESKTOP.md#linux-x86-64) describe the toolchain. The example produces a pair of logs for inspection. Each log covers three models with five questions per mode.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/labels/pilot"
w=$(mktemp -d)
python3 -BS "$d/check.py" --save-first "$w/labels_first.py"
cp "$d/message_first.py" "$w/"
for version in labels_first message_first; do
    for model in qwen3-0.6b granite-moe qwen2.5-1.5b; do
        for mode in full short; do
            echo "$model $mode"
            opts=()
            if [[ $mode == full ]]; then opts=(--full); fi
            PYTHONPATH="$s/scripts" taskset -c 0,2,4 python3 -Bu "$w/$version.py" \
                "$model" "$d/demo.jsonl" --threads 3 --mask 0x15 "${opts[@]}"
        done
    done >"$w/$version.log"
    diff -u "$d/$version.log" "$w/$version.log"
done
~~~
