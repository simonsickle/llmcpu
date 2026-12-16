# Selecting CSV rows before sending a question to a local Qwen model

[Results](summary.md) · [Responses and individual timings](captures.json) · [Two new files](release.patch.gz) · [Source hashes](source.sha256)

Use this for lookups that mention a complete key, such as “What is the desk for Willem Hill?” The table helper can send the header and the entire matching row, including the other columns. The model still has to pick the desk and produce the answer. The helper never sees an answer key.

**Selection changes the prompt.** It can change the quality and length of the answer. Use `--all-rows` for totals, questions spanning a whole column, or requests that do not contain a complete key. With `--key Name`, matching ignores case and checks phrase boundaries. Multiple matching rows stay in CSV order. A question with no match stops preprocessing. Inspect the JSON Lines before passing them to the model if unsure.

## Try the three questions

The [driver](table.py) exports a fictional 144-row staff directory, three original questions and twelve additional ones. Run the following from the repository root with the [long-context client](../README.md) and `scripts/table_prompts.py` installed. The [source instructions below](#reconstruct-the-source) recreate the two changes in a fresh directory.

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/dense/long/focus
work=$(mktemp -d)
python3 -BS "$d/table.py" example --dest "$work/data"
python3 scripts/table_prompts.py "$work/data/staff.csv" "$work/data/questions.jsonl" \
    --delimiter ';' --key Name \
    --instruction 'Use this staff directory. Match both the name and the branch. Answer with just the requested field.' \
    >"$work/selected.jsonl"
python3 scripts/batch_prompts.py qwen2.5-1.5b "$work/selected.jsonl" \
    --threads 3 --mask 0x15 --steps 16 --slots 1 --ctx 4096 --weights mapped --reuse-prefix
~~~

Replace `--key Name` with `--all-rows` for the full-directory control. For Qwen3, use `qwen3-4b` and append `--tuned-ops`. The worker mask selects Linux CPUs 0, 2 and 4 on the measurement host. If needed, change or omit the mask on your own computer.

## What ran

Both variants take the same CSV and questions. The full control must reproduce the exact prompt and response bytes of the [earlier chat commands](../chat/summary.md). The selected variant changes just the rows between the CSV header and the question. A second set of twelve lookups covers two people from each branch. Those twelve use selection only and are excluded from timing.

* Three CPU workers run a single mapped Q4_K_M slot with a 4,096-token context and a 16-token output limit per question. Both variants request prefix reuse. The full control can reuse 2,048 input tokens on each follow-up. The selected prompts do not reach one 256-token block. The table counts logical prompt lengths, including reused tokens.
* Qwen3 requests tuned attention in both variants. A shorter prompt can fall below a kernel’s eligibility threshold. The driver checks the launcher’s report separately from its answers.
* The exact-field grade compares each answer with the CSV after trimming outer whitespace. The natural-stop count records EOS independently. There is no assumption of identical responses between variants.
* Each timed pair runs two fresh commands, once with all rows (A) and once with selection (B). The launch order is AB, BA, BA, AB. Each clock starts before the table helper runs. The driver checks the helper’s output, sends those bytes to the client through a pipe and measures delivery of complete JSON Lines and process exit. The clocks include server startup and shutdown where applicable. Writing the example files and checking the model digest happen outside the clock. File pages may already be cached.
* Each timed output and launcher report must match that variant’s own check. The [collector](collect.py) independently reads field values from the CSV and recalculates the paired ratios, wins and order splits. This comparison covers the entire workflow, including any change in answer length.

## Verify offline

From the repository root, use Linux and Python 3.11 or later. No weights or server are required. Add `--complete` to check for both models’ scorecards and both timing reports. With `--history`, the collector also replays the [parent source check](../collect.py) in a checkout containing the original base revision.

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/dense/long/focus
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_table.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Reconstruct the source

The experiment keeps the [same server](../launch.sha256) and 352 parent files. It adds a table helper and unit tests. The [launch manifest](launch.sha256) also identifies the driver. This example uses a temporary source export, leaving the checkout unchanged.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/prefix-blocks/dense/long/focus"
w=$(mktemp -d)
s="$w/src"
mkdir "$s"
base=$(python3 -BS -c 'import json,sys; print(json.load(open(sys.argv[1]))["base"])' "$d/../captures.json")
git archive "$base" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
gzip -dc "$d/../release.patch.gz" | git -C "$s" apply --no-index --whitespace=error-all -
gzip -dc "$d/release.patch.gz" | git -C "$s" apply --no-index --whitespace=error-all -
(cd "$s" && sha256sum -c "$d/source.sha256")
(cd "$s" && python3 -B -m unittest discover -s tests -p 'test_table_prompts.py')
~~~

For a repeat on the recording host, provide the original GGUFs and the exact server executable at `$s/build/linux/bin/llama-server`. A new build may have a different digest. Keep `d`, `w` and `s` from the preceding block. Use the Linux CPU set above on a quiet host.

~~~bash
ln -s "$PWD/models" "$s/models"
for tag in q2 q3; do
    out="$w/focus143-$tag"
    args=(--source "$s" --model "$tag" --pins "$d/launch.sha256")
    taskset -c 0,2,4 python3 -BuS "$d/table.py" check "${args[@]}" --out "$out-check.json" >"$out-check.log"
    taskset -c 0,2,4 python3 -BuS "$d/table.py" time "${args[@]}" --proof "$out-check.json" \
        --out "$out-time.json" >"$out-time.log"
    python3 -BS "$d/table.py" audit --pins "$d/launch.sha256" --proof "$out-check.json" \
        --out "$out-time.json" | cmp - "$out-time.log"
done
~~~
