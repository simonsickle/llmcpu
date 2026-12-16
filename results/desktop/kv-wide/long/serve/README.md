# Qwen3 0.6B beyond 4,096 visible keys

[Results](summary.md) · [Capture hashes](captures.json) · [Native build](../build.json) · [Launcher](../../hint/integrated/live.py)

The paired and long arms run the same Linux executable with mapped Q8_0 weights, FP16 K/V, one slot, an 8,192-token context and three CPU workers pinned to 0, 2 and 4. Both set `LLMCPU_KV512=1` and `LLMCPU_KV512_PREFETCH=1`. Only the long arm sets `LLMCPU_KV512_LONG=1`. With more than 4,096 visible keys the paired arm takes the original fallback. The long arm may continue using paired AVX-512 attention through 8,192 positions.

Each phase keeps one server resident per arm and issues only one request at a time. The launcher must pass the expected flags and controls unchanged. The input IDs come from the published Qwen3 directory and question bank. Two branch tokens force exact rollbacks, allowing almost the entire prompt history to be reused.

| Request per arm | Prompt IDs | Cached IDs | Newly processed IDs |
| --- | ---: | ---: | ---: |
| Cold boundary check | 4,095 | 0 | 4,095 |
| First extension | 4,097 | 3,840 | 257 |
| First warm replay | 4,097 | 4,096 | 1 |
| Second extension | 7,169 | 4,096 | 3,073 |
| Second warm replay | 7,169 | 7,168 | 1 |

All requests return 17 greedy IDs, including the first token from prefill and 16 singleton decode steps. On the first request, both servers must emit the paired and prefetch markers at zero-based position 4,095. Only the long arm may emit the long marker, at position 4,096. The check validates each marker relative to the slot view, score and token delivery. The timing run verifies marker order relative to streamed IDs with score logging disabled.

The check compares 85 complete FP32 score-vector digests per arm, covering 12,914,560 values, plus the delivered IDs, response text and exact cache work. The same-build reference is the paired arm. The earlier published study supplies the tokenizer inputs.

Timing requires the exact score-check JSON. After each warm replay, eight matched pairs repeat that length, four in each order. The primary interval spans 16 singleton decode steps, from delivery of the first through the seventeenth token. Each ratio divides paired time by long time. Values above one favor the extension. The JSON includes every ratio, both order splits, totals, first-token and whole-request latency, and server-reported generation times.

## Verify the archive offline

Run from the repository root. The collector checks the native receipt, server SHA-256 and controller source digests, decompresses each original record, verifies the exact score proof and timing dependency, and reconstructs the console logs and table. No model or compiled server is needed.

~~~sh
study=results/desktop/kv-wide/long/serve
python3 -BuS "$study/test_long.py" -v
python3 -BuS "$study/collector.py"
(cd "$study" && sha256sum -c SHA256SUMS)
~~~

## Repeat the runs

Set `study` to the directory containing `long.py` and `repo` to the patched source export. Set `sha` to the SHA-256 of the server from the build receipt. The export needs `build/linux/bin/llama-server` and `models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf`. Use an otherwise idle machine and run the two capture commands sequentially.

~~~sh
set -eu
study=results/desktop/kv-wide/long/serve
repo=local-runs/index-check/long91
sha=51bce86a0c66a45c4f6a60be7e1c5a05c6bc9a7ac7cf928a46b14218ddde336b
out=$(mktemp -d)
check=$out/long91-3-mapped-check
time_run=$out/long91-3-mapped-time
python3 -BuS "$study/test_long.py" --source "$repo" -v
taskset -c 0,2,4 python3 -BuS "$study/long.py" check --repo "$repo" \
    --server-sha "$sha" --out "$check.json" >"$check.log" 2>&1
taskset -c 0,2,4 python3 -BuS "$study/long.py" time --repo "$repo" \
    --server-sha "$sha" --proof "$check.json" --out "$time_run.json" >"$time_run.log" 2>&1
~~~

The audit checks the raw JSON without a model or executable. Compare its output to the original transcript.

~~~sh
python3 -BuS "$study/long.py" audit --server-sha "$sha" --out "$check.json" >"$check.audit"
cmp "$check.log" "$check.audit"
python3 -BuS "$study/long.py" audit --server-sha "$sha" --proof "$check.json" \
    --out "$time_run.json" >"$time_run.audit"
cmp "$time_run.log" "$time_run.audit"
~~~

To compare fresh captures to the published ones, keep each JSON file beside its console log. The collector compares the scores and answers while validating each run's own timestamps. It leaves the archive unchanged.

~~~sh
python3 -BuS "$study/collector.py" --compare "$out"
~~~

## Add original records

For the first publication, initialize the empty archive with the successful check. Append the matching timing pair when available. Both actions require the pinned native receipt. Existing raw records are immutable.

~~~sh
python3 -BuS "$study/collector.py" --initialize --add "$check.json"
python3 -BuS "$study/collector.py" --add "$time_run.json" --complete
python3 -BuS "$study/collector.py" --complete
~~~
