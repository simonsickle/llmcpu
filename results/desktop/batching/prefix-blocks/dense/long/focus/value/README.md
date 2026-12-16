# Test a value-only instruction with selected rows

[Results](summary.md) · [Answers and exact fields](captures.json) · [Command driver](value.py) · [Earlier comparison](../summary.md)

The earlier 15 directory questions exposed a formatting issue. Qwen2.5 sometimes added a field name to the right value. This follow-up changes only the instruction before the selected CSV row. It leaves the questions, header, CSV fields, model files and [server](../launch.sha256) unchanged.

**Original**

> Use this staff directory. Match both the name and the branch. Answer with just the requested field.

**Value only**

> Find the requested field in the matching row. Return only its exact value, without a field name, label, or explanation.

Each model runs two fresh commands per instruction, one for the original three lookups and another for the twelve additional questions. The two original commands must reproduce the [earlier replies](../summary.md) byte for byte. The fifteen questions informed this follow-up, so their results are exploratory.

A fifth command uses only the value-only instruction on a separate fictional inventory of 24 products. Ten questions ask for warehouses, quantities or storage bins using distinct SKU keys. The fixture includes punctuation, digits and accented city names. **There is no matched control on this stock sheet.**

The [CSV tool](../README.md) keeps the header and the one row matching the complete name or SKU. The model still chooses the requested field. The [checker](collect.py) compares each answer with the source value after trimming outer whitespace. It retains wrong answers, labels, punctuation and explanations. The EOS count measures natural stops independently. These checks do not time the commands or establish numerical equivalence between different prompts.

## Try the input

Run from the repository root after preparing the [same launcher and weights](../README.md). The example writes both tables and all three question sets to a new directory. Use the same command for Qwen3 4B with `qwen3-4b` and `--tuned-ops`. For inventory questions use `inventory.csv`, `stock.jsonl` and `--key SKU`.

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/dense/long/focus/value
w=$(mktemp -d)
python3 -BS "$d/value.py" example --dest "$w/queries"
python3 scripts/table_prompts.py "$w/queries/staff.csv" "$w/queries/extra.jsonl" \
  --delimiter ';' --key Name \
  --instruction 'Find the requested field in the matching row. Return only its exact value, without a field name, label, or explanation.' | \
  python3 scripts/batch_prompts.py qwen2.5-1.5b --threads 3 --mask 0x15 --steps 16 \
    --slots 1 --ctx 4096 --weights mapped --reuse-prefix
~~~

## Verify offline

Use Python 3.11 or newer on Linux. Add `--complete` to require both model reports. These checks use the earlier published commands and need no GGUF.

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/dense/long/focus/value
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_value.py" -v
python3 -BS "$d/collect.py"
~~~

For a live replay, set `s` to the absolute path of the [original source export and executable](../launch.sha256). Each launch checks the deployment, CPU affinity, model identity, input bytes, operator report and completion records. A new executable may have a different digest.

~~~bash
w=$(mktemp -d)
p="$d/../launch.sha256"
python3 -BS "$d/value.py" preflight --source "$s" --pins "$p"
for k in q2 q3;do
    taskset -c 0,2,4 python3 -BS "$d/value.py" check --model "$k" --source "$s" --pins "$p" --out "$w/$k.json"
    python3 -BS "$d/value.py" audit --out "$w/$k.json" --pins "$p"
done
~~~
