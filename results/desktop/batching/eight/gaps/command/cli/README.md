# From 32 chat prompts to ordered replies

[Results](summary.md) · [All ratios](captures.json) · [Scored server](../launch.sha256) · [Launcher](commands.py)

Run [the JSON Lines client](../../../../../../../scripts/batch_prompts.py) on the [same multilingual questions](../../natural/check.py) as the [slot study](../README.md). The experiment uses the ordinary client for parsing, chat templates, tokenization, assignment of new work as each slot becomes free, writing replies in order and shutting down the server.

The input mixes short answers and longer tasks with different output limits. When some requests finish before others, the remaining busy slots can have gaps. With `--slot-gaps`, the server can group those requests for attention while keeping each history separate.

~~~sh
d=results/desktop/batching/eight/gaps/command/cli
python3 -BS "$d/commands.py" questions >questions.jsonl
python3 scripts/batch_prompts.py granite-moe --slots 8 --ctx 256 --threads 3 --weights repack <questions.jsonl
python3 scripts/batch_prompts.py granite-moe --slot-gaps <questions.jsonl
~~~

## What is compared

Each command launches a fresh client and server. The two eight-slot settings use the same executable and repacked GGUF. Both use three workers, 256 positions per slot and Linux CPUs 0, 2 and 4. The launcher checks the pool policy before submitting work. The indexed setting must also report actual use on standard error. Only the usual launcher diagnostics run. The controller never intercepts a request or replaces the scheduler.

* A separate serial run uses one slot. All launches must return byte-identical JSON Lines, with the same 32 IDs, in input order. Each row's text digest, token counts and stopping reason are checked against the serial reference from the [full score comparison](../summary.md). Text equality does not imply factual accuracy. The short limits can truncate longer answers.
* Timing compares A, the ordinary eight-slot client, with B, the indexed client, over four pairs in AB, BA, BA, AB order. All eight launches receive the same bytes through standard input. The GGUF is hashed once before the sequence, which can warm the filesystem cache. No elapsed time is inferred from the initial three checks.
* Each clock starts before launching Python. Answer clocks end when the parent reads a complete JSON line from the child’s stdout pipe. Several complete lines can arrive together. The whole-command interval includes setup, model loading, inference, delivery of all answers and shutdown. The [collector](collect.py) recomputes paired ratios directly from the observed clocks. A ratio above one favors B.

## Verify offline

From the repository root on Linux with Python 3.11 or newer, run the following. Add `--complete` to require both checks and both timings.

~~~sh
d=results/desktop/batching/eight/gaps/command/cli
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_commands.py" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on the measured build

Use the source export with the exact [parent launcher and server hashes](../launch.sha256), both original model files and an AVX-512 VNNI host. Let `s` point to that export. Compiler versions and build paths can affect the executable hash. The controller checks the parent identity before starting.

~~~bash
set -euo pipefail
p=results/desktop/batching/eight/gaps/command
d=$p/cli
w=$(mktemp -d)
python3 -BS "$d/commands.py" preflight --pins "$p/launch.sha256" --source "$s"
for key in granite q3;do
    f="$w/cli140-$key"
    cmd=(taskset -c 0,2,4 python3 -BuS "$d/commands.py")
    args=(--source "$s" --pins "$p/launch.sha256" --model "$key")
    "${cmd[@]}" check "${args[@]}" --out "$f-check.json" >"$f-check.log"
    "${cmd[@]}" time "${args[@]}" --proof "$f-check.json" --out "$f-time.json" >"$f-time.log"
    python3 -BS "$d/commands.py" audit --pins "$p/launch.sha256" --proof "$f-check.json" --out "$f-time.json" | cmp - "$f-time.log"
done
~~~
