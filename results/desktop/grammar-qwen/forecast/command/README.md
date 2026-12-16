# Timing the Qwen JSON forecast command

[Measurements](summary.md) · [Statistics](captures.json) · [Controller](command.py) · [Original native build](../fence/link.json)

The [24-name task](../serve/README.md) asks for an ordered array of strings with one name per line. Both commands use the [same schema](../../../../../tests/qwen/string-list.json), the same mapped model, a 2,048-token context, a 512-token microbatch and three workers on Linux CPUs 0, 2 and 4. The model files are Qwen3 0.6B Q8_0 and Qwen2.5 1.5B Q4_K_M.

* A uses `--draft schema --draft-tokens 15 --weights mapped`.
* B uses `--schema-forecast`. It can propose an early list prefix and up to 63 tokens from an aligned forecast. The target still checks every proposed token against its own scores and grammar. The [native matcher](../fence/README.md) also recognizes a Markdown opening emitted before the array.

The check first runs both settings with score collection. It compares prompt and generated IDs, exact visible text, termination and every committed vocabulary vector with [direct decoding](../serve/summary.md). Both types of forecast must contribute accepted tokens. An untimed pair of fresh commands must then reproduce the answers and proposal traces.

Timing uses four further pairs in AB, BA, BA, AB order. Every command starts its own client and server with score collection disabled. The controller checks the complete output, exit status, stop reason, token counts, kernel selection and proposal traces. The launch clocks include setup. The request clocks begin after the server is ready. The longest gap covers successive streamed chunks, which can arrive in bursts. Linux can retain file pages between launches. This measures a predictable list on one CPU host.

## Verify offline

Use Python 3.11 or newer from the project root. The [collector](collect.py) replays the checks and every original console transcript. Add `--complete` to require all four reports. Add `--history` to replay the [launcher patch](release.patch.gz) against the two original files in a checkout with [the base revision](https://github.com/simonsickle/llmcpu/commit/546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113) in its SHA-256 Git history.

~~~bash
set -euo pipefail
d=results/desktop/grammar-qwen/forecast/command
python3 -BS "$d/test_command.py" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat on Linux

Follow the [native build instructions](../fence/README.md) in a fresh source export `s`. Supply the two original models under `$s/models/<alias>/`. Use an AVX-512 VNNI host with the three listed logical CPUs. Run the commands from the project root with `s` set to the absolute export path. An independent build may have a different executable digest. Keep its new manifest and reports together.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/grammar-qwen/forecast/command"
w=$(mktemp -d)
gzip -dc "$d/release.patch.gz" | patch -d "$s" -p1 -F0 --batch --forward -s
(cd "$s" && sha256sum -c "$d/after.sha256")
h=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
python3 -BS "$d/command.py" prepare --source "$s" --pins "$w/launch.sha256" --server-sha "$h"
for tag in q3 q2; do
    model=qwen3-0.6b
    if [[ $tag == q2 ]]; then model=qwen2.5-1.5b; fi
    file="$w/schema112-$tag"
    argv=(--source "$s" --pins "$w/launch.sha256" --model "$model")
    taskset -c 0,2,4 python3 -BuS "$d/command.py" check "${argv[@]}" \
        --out "$file-check.json" >"$file-check.log" 2>&1
    taskset -c 0,2,4 python3 -BuS "$d/command.py" time "${argv[@]}" \
        --proof "$file-check.json" --out "$file-time.json" >"$file-time.log" 2>&1
    python3 -BS "$d/command.py" audit --pins "$w/launch.sha256" --out "$file-check.json" | cmp - "$file-check.log"
    python3 -BS "$d/command.py" audit --pins "$w/launch.sha256" \
        --proof "$file-check.json" --out "$file-time.json" | cmp - "$file-time.log"
done
~~~
