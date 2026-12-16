# Natural chat with a partial directory prefix

[Results](summary.md) · [Responses and cache counts](captures.json) · [Source and server hashes](../launch.sha256)

The [driver](chat.py) runs the ordinary JSON Lines client twice on each model. Both commands use one mapped 2,048-token slot, three CPU workers and `--reuse-prefix`. The second command adds `--partial-prefix`. Each starts with an empty cache, honors EOS and allows up to 16 generated tokens per reply.

The first two questions use the [earlier staff directory](../../combined/chat/README.md) with its last two West rows removed. This places both questions in the same final 256-token block on each model. A short arithmetic question breaks the shared prefix before the first question repeats. Only the second lookup should see a cache hit. Partial reuse must save at least 32 more prompt tokens and leave at least 64 queries in both final chunks.

The [observer](../../combined/chat/observe.py) captures the template, tokenizer and completion exchanges. The check compares prompt IDs, reported output IDs when available, stop reasons, token counts and the complete JSON Lines output byte for byte. It grades the replies separately against Paris, Vancouver, 4 and Paris after trimming whitespace. A recorded rejection means a field or natural stop failed despite matching outputs. See the [separate score checks](../edges/summary.md) for vocabulary parity. This chat comparison makes no speed claim.

## Verify offline

Run from the project root with Python 3.11 or later. Add `--complete --require-pass` to the collector to require both models, all eight answers and eight natural stops.

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/dense/partial/chat
python3 -BS "$d/test_chat.py" --pins "$d/../launch.sha256" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat on Linux

Use the [measured source and server](../README.md) with the original GGUFs in `models` and CPUs 0, 2 and 4 available. Set `s` to that export's absolute path. The driver checks the exact deployed hashes. Rebuilding elsewhere can change the executable hash.

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/dense/partial/chat
p=$d/../launch.sha256
out=$(mktemp -d)
python3 -BS "$d/chat.py" preflight --pins "$p" --source "$s"
for model in qwen2.5-1.5b qwen3-4b; do
    stem=chat121-q2-check
    if [[ $model == qwen3-4b ]]; then stem=chat121-q3-check; fi
    args=(--pins "$p" --out "$out/$stem.json")
    taskset -c 0,2,4 python3 -BuS "$d/chat.py" check --source "$s" --model "$model" "${args[@]}" >"$out/$stem.log" 2>&1
    python3 -BS "$d/chat.py" audit "${args[@]}" | cmp - "$out/$stem.log"
done
~~~

The [collector](collect.py) can compare the original reports and logs with their compressed copies using `--compare DIR`. Fresh runs have their own process and timing records.
