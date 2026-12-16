# Repeat the JSON column experiment

Use a clean Linux x86-64 copy of the [recorded llmcpu base](../receipts/base) with the pinned llama.cpp b13171 dependency. Set `archive` to this directory in the evidence checkout. Both [the original patch](candidate.patch.gz) and [the staged diff](release.patch.gz) are included. Apply only one. The driver hashes the original patch even when the staged diff is used to build.

The [frozen Python driver](pilot.py) expects its directory two levels below the repository root. The following commands preserve its bytes, use a fresh directory and keep the archived records separate. Run them from the clean base tree, with Python 3.11 or newer, CMake, Ninja, GCC, gzip, patch, and the three available CPU IDs used here. The regular build script can prepare the pinned dependency. Supply the weights using the repository's fetch command on a connected machine if needed.

~~~bash
set -eu
archive=/absolute/path/to/results/desktop/document-alignment/columns/replay
mkdir -p local-runs
run=$(mktemp -d local-runs/column-replay.XXXXXXXX)
cp "$archive/pilot.py" "$run/"
gzip -dc "$archive/candidate.patch.gz" > "$run/candidate.patch"
gzip -dc "$archive/release.patch.gz" | patch --batch --forward --fuzz=0 -p1
JOBS=3 bash scripts/build_desktop.sh
python3 scripts/fetch_desktop.py qwen3-0.6b
python3 scripts/fetch_desktop.py qwen2.5-1.5b
~~~

The [compiler receipt](../receipts/version.log) identifies the measured server. A fresh build can have different binary hashes. Use one build for all phases in a pair. The [ordinary native check](../receipts/ungrouped.log) and the [additional check](../receipts/kv512.log) ran with the staged source. The latter enabled both `LLMCPU_KV512=1` and `LLMCPU_COLUMN_PROBE=1`. The pilot clears inherited kernel flags and changes only the column switch between the two schema arms.

~~~bash
tool=(taskset -c 0,2,4 python3 -BuS "$run/pilot.py")
server=build/linux/bin/llama-server
for spec in 12:qwen3-0.6b 24:qwen3-0.6b 12:qwen2.5-1.5b; do
    size=${spec%%:*}
    model=${spec#*:}
    "${tool[@]}" proof "$model" --rows "$size" --binary "$server" \
        --out "$run/column80-$size-proof-$model.json" > "$run/column80-$size-proof-$model.log"
done
"${tool[@]}" timing qwen3-0.6b --rows 12 --binary "$server" --rounds 4 \
    --proof "$run/column80-12-proof-qwen3-0.6b.json" \
    --out "$run/column80-12-time-qwen3-0.6b.json" > "$run/column80-12-time-qwen3-0.6b.log"
~~~

The harness supplies [the directory](staff.csv) through the bundled document template. The schema is `{"type":"array","items":{"type":"string"}}`. The original questions and expected arrays come from the base tree's `results/desktop/document-alignment/slot_scores.py`. The new probe sees no expected answer. Each run preserves the actual prompt IDs, delivered IDs, verification events, answers and checks. Use only the public fixture. Token traces expose the input.

The timing command rechecks every proof response and requires at least one accepted trial on a correct array. It permits the original model's formatting failures and records them separately. Fresh reports are independent reproductions. The main archive verifier pins the published machine, source hashes and captured server.
