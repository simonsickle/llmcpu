# Both Qwen commands on one CPU build

[Measured command output](combined.json.gz) · [Console log](combined.log) · [Launch manifest](launch.sha256)

Both launchers import `scripts/local.py`. This check loads their combined changes with the [JSON forecast server](../grammar-qwen/forecast/fence/link.json) and compares each command to its original experiment. All three GGUFs use mapped weights, a 2,048-token context and three workers on Linux CPUs 0, 2 and 4.

| Command | Model | Generated IDs | Committed FP32 scores compared | Additional checks |
| --- | --- | ---: | ---: | --- |
| `--schema-forecast` | Qwen3 0.6B | 121 | 18,384,256 | 113 of 113 proposals accepted |
| `--schema-forecast` | Qwen2.5 1.5B | 125 | 18,992,000 | 114 of 119 proposals accepted |
| `--reuse-prefix --tuned-ops` | Qwen3 4B | 12 | 1,823,232 | 1,024 of 2,225 prompt IDs reused |

For each model the [driver](check.py) first records score digests with instrumentation enabled. The list tests also repeat a short unrelated prompt before and after the list to check state reset. The counts above cover the list or the three directory prompts. The driver then starts a fresh Python process with the regular command and checks stdout, stop reasons and operation reports.

* Both [list commands](../grammar-qwen/forecast/command/summary.md) produced all 24 names in order. The comparison includes the original direct decoding reference and the sequence of early, wide and literal proposals.
* The [directory test](../batching/prefix-blocks/tuned/summary.md) uses three raw prompts. The score pass requests four tokens per question with EOS ignored. The regular command honors EOS. All three replies reached the four-token limit with identical text. These are clipped continuations. The test checks output parity and AVX-512 attention selection without grading the answers.

This run checks integration. The paired latency experiments used their own separate source exports.

## Check offline

Use Python 3.11 or later from the project root. The [verifier](verify.py) checks the archive hashes, recomputes the console output and tests ten altered reports. Add `--history` in a checkout with the [base revision](https://github.com/simonsickle/llmcpu/commit/546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113) and GNU patch to check that both orders of application produce exactly the measured files.

~~~bash
set -euo pipefail
d=results/desktop/qwen-commands
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/verify.py"
~~~

## Repeat on Linux

Use a host with AVX-512 VNNI and CPUs 0, 2 and 4 available. Start with a fresh export of the base revision at absolute path `s`. Put the three original GGUFs under `$s/models/<alias>/` and the pinned b13171 checkout at `$s/.deps/llama.cpp`. Follow the [Linux build instructions](../../../DESKTOP.md#linux-x86-64) for dependencies. Run from this checkout. The [native patch](../grammar-qwen/forecast/fence/release.patch.gz) goes first, followed by the [schema launcher](../grammar-qwen/forecast/command/release.patch.gz) and the [batch launcher](../batching/prefix-blocks/tuned/release.patch.gz).

~~~bash
set -euo pipefail
d="$PWD/results/desktop/qwen-commands"
work=$(mktemp -d)
for part in grammar-qwen/forecast/fence grammar-qwen/forecast/command batching/prefix-blocks/tuned; do
    gzip -dc "$d/../$part/release.patch.gz" | patch -d "$s" -p1 -F0 --batch --forward --no-backup-if-mismatch -s
done
bash "$s/scripts/build_desktop.sh" --offline
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
launcher=$(awk '$2=="scripts/local.py" { print $1 }' "$d/launch.sha256")
args=(--pins "$work/launch.sha256" --server-sha "$server")
python3 -BS "$d/check.py" prepare --source "$s" --local-sha "$launcher" "${args[@]}"
taskset -c 0,2,4 python3 -BuS "$d/check.py" run --source "$s" "${args[@]}" \
    --out "$work/combined.json" >"$work/combined.log" 2>&1
python3 -BS "$d/check.py" audit "${args[@]}" --out "$work/combined.json" | cmp - "$work/combined.log"
~~~

An independent build can embed different paths and have another binary hash. The archive verifier always requires the original server. Keep a fresh run's manifest, report and log together.
