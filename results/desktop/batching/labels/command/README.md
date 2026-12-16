# Choosing a label without generating its entire name

[Results](summary.md) · [Per-message answers and times](captures.json) · [Inputs](cases.py) · [Client change](release.patch.gz)

When a CPU model must choose from a fixed list, it can identify the answer long before it has spelled the label. For example, `Billing and refunds` is the only route starting with B in these questions. After the model emits `B`, the client can return the complete label. This is useful for routing a queue of messages when only the selected category matters.

## Try it

Use a checkout containing the [measured client](label_prompts.py) in `scripts/`, the CPU server and one of `granite-moe`, `qwen3-0.6b` or `qwen2.5-1.5b`. Run from the repository root.

~~~bash
d=results/desktop/batching/labels/command
python3 -BS "$d/cases.py" | python3 scripts/label_prompts.py granite-moe --threads 3
~~~

For your own questions give the client a JSON Lines file as the second argument or send it one object per line. For example, a line could contain the following request.

~~~json
{"id":42,"prompt":"Please send my parcel tracking number.","choices":["Billing and refunds","Delivery and tracking","Technical support"]}
~~~

The `id` is optional. It defaults to the input line number. Supply 2 through 32 distinct labels, each with 1 through 128 printable ASCII characters and no outer spaces. The chat prompt, longest possible answer and two spare positions must fit in 512 positions. The client reserves a token for every character of the longest label plus the end token in both modes. It disables prompt reuse and uses one mapped CPU slot.

The `label` field is the selected option. The `model_text` field shows exactly what the model generated. A `limit` stop can leave only a prefix. The client expands a prefix only if exactly one allowed label begins with it. Ambiguous, empty or invalid completions fail the request. `generated_tokens` counts the actual decisions. To compare with generation through the end token, add `--full`.

## How the limit works

Both modes use the same message-first prompt, option order and grammar. The grammar restricts the answer to one of the supplied strings. Both modes decode greedily. The default computes a fixed token budget before generation. It takes the longest common prefix of any two labels and adds one. Each nonempty token piece advances the answer by at least one printable ASCII character. A single piece can contain several characters, so the choice can become clear before that budget expires.

The 12 routing messages have six choices with distinct initials. Their budget is one token each. The remaining four messages test shared prefixes. `Invoice` and `Invoice dispute` have seven common characters, allowing up to eight tokens. Ending immediately after `Invoice` resolves that tie. `Card charged twice` and `Card declined` share five characters including the space, allowing up to six tokens.

## Agreement and accuracy

The [pilot](../pilot/README.md) led to the choice of message-first wording. The client in this experiment is byte-identical to the [pilot’s second version](../pilot/message_first.py). The 16 hand-written messages here are different from the five pilot messages. Each of the six positions holds the intended choice twice in the routing group. These examples do not estimate general accuracy. Both modes can make the same mistake, especially when the choices do not include a good answer.

The [driver](labels.py) runs both modes on AVX-512 VNNI and on the same host with AVX-512 and VNNI disabled. Each diagnostic repeats the first question at the end and checks that the answer and scores recur. Tables exclude this reset. Within each CPU path the modes must match the prompt, grammar, chosen label and all token IDs and FP32 vocabulary digests through the last bounded decision. There is no comparison to ungenerated suffix scores. The [collector](collect.py) recomputes the distinguishing lengths and reports each incorrect label against the [intended choices](cases.py).

## Timing

Both score checks must pass before timing a model. The timing run uses the automatic CPU path with three workers on Linux CPUs 0, 2 and 4. Each command starts a new Python process and CPU server with all 16 messages already available on standard input. It must reproduce the output lines of its own diagnostic with score logging off. The launch order is full then bounded, bounded then full, bounded then full, full then bounded.

The parent timestamps the first, twelfth and sixteenth complete output lines and process exit, all measured from before launching Python. Lines received in the same read share a timestamp. Exit includes shutdown. GGUF hash verification may warm file pages before the commands run. Token savings can exceed elapsed-time savings because both modes still load the model and evaluate every prompt.

## Verify offline

From the repository root, use Python 3.11 or later. Keep the [earlier CPU build](../../prefix-blocks/gpt-oss/extended/README.md), [command protocol](../../prefix-blocks/dense/window/window.py), [archive writer](../../prefix-blocks/dense/partial/collect.py) and pilot in place. These commands need neither weights nor an executable.

~~~bash
set -euo pipefail
d=results/desktop/batching/labels/command
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_labels.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

Add `--complete` to require all nine captures. With the original Git history, `--history` checks 358 [parent files](parent.sha256) at the [measured revision](base.txt). The [earlier server](../../prefix-blocks/gpt-oss/extended/launch.sha256) has SHA-256 `48b7c02574a51d19f66e3b6a73f1cd702cc8fb8803db82b6125312a56fb31e61`. Its source inventory differs from this parent only in `scripts/batch_prompts.py` and `tests/test_prefix_blocks.py`. The [patch generator](patch.py) adds two Python files and edits no existing file, so [before.sha256](before.sha256) is empty. The archived and regenerated patches must each reproduce the [two additions](after.sha256).

## Repeat on Linux

Use the [desktop prerequisites](../../../../../DESKTOP.md#linux-x86-64), llama.cpp b13171 at `.deps/llama.cpp` and the three downloads under `models` on an idle AVX-512 VNNI machine with CPUs 0, 2 and 4 available. A new build path or toolchain can change the executable digest. Keep the new results and launch manifest together.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/labels/command"
w=$(mktemp -d)
s="$w/src"
mkdir -p "$s/.deps"
git archive "$(cat "$d/base.txt")" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/.deps/llama.cpp" "$s/.deps/llama.cpp"
ln -s "$PWD/models" "$s/models"
(cd "$s" && sha256sum -c --quiet "$d/parent.sha256")
gzip -dc "$d/release.patch.gz" | git -C "$s" apply --no-index --whitespace=error-all -
(cd "$s" && sha256sum -c --quiet "$d/source.sha256")
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ninja -C "$s/build/linux" -j3 llama-server
python3 -B "$s/tests/test_label_prompts.py" -v
cp "$d"/{parent,source,before,after}.sha256 "$w/"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
p="$w/launch.sha256"
cmd=(taskset -c 0,2,4 python3 -BuS "$d/labels.py")
args=(--source "$s" --pins "$p")
for mode in prepare preflight; do
    "${cmd[@]}" "$mode" "${args[@]}" --server-sha "$server"
done
for phase in check avx2 time; do
    for key in granite q3 q2; do
        run="$w/label199-$key"
        refs=()
        opts=()
        action=$phase
        if [[ $phase == avx2 ]]; then action=check; opts=(--avx2); fi
        if [[ $phase == time ]]; then refs=(--proof "$run-check.json" --fallback "$run-avx2.json"); fi
        "${cmd[@]}" "$action" --model "$key" "${args[@]}" "${opts[@]}" "${refs[@]}" \
            --out "$run-$phase.json" >"$run-$phase.log" 2>&1
        python3 -BS "$d/labels.py" audit --pins "$p" --out "$run-$phase.json" \
            "${refs[@]}" | cmp - "$run-$phase.log"
    done
done
~~~
