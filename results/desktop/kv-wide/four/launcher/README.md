# Qwen3 4B long chats with `--tuned-ops`

[Command results](summary.md) · [Verified server comparisons](../serve/summary.md) · [Launcher patch](release.patch.gz) · [Source hashes](after.sha256)

The preset selects mapped weights when the Qwen3 4B caller leaves `--weights` at its automatic default. Explicit `--weights mapped` works too. A conflicting storage mode, weight-pack request or operator setting raises an error. Other Qwen3 4B commands retain their usual loading policy.

The [driver](chat.py) asks for the first three example field names in the [RowForecast article](../../../row-forecast.md). It launches the bundled CPU runtime twice, using `--weights mapped` first and then `--tuned-ops` without a weight option. Both use the same Qwen3 4B Instruct 2507 Q4_K_M GGUF, three CPU workers, 4,096 context positions and a 256-token microbatch. Each launches a fresh process. The first command must emit no pairing markers. The preset reports dispatch on standard error, keeping the answer on standard output.

- Automatic dispatch requires paired AVX-512, prefetch and the four-query trace. This route handles 32 query heads sharing eight FP16 key/value heads, with three workers, key 2,049 visible and at most 4,096 positions including padding.
- The AVX2 control sets `LLMCPU_AVX512=0 LLMCPU_VNNI=0` on both commands. The preset must report fallback and neither process may report the wide kernels.

The check compares answer bytes, finish reason, token counts, loading mode and batch configuration. The [server study](../serve/README.md) separately measured timings and compared complete vocabulary score digests.

## Verify saved data

From the repository root, use Python 3.11 or newer and GNU patch. The [collector](collect.py) reconstructs both launcher changes from the [earlier archived originals](../preset/source.json.gz), checks the original native build, replays each captured transcript and regenerates the table. Add `--complete` to require both pairs. No server or model is needed for these commands.

~~~bash
set -euo pipefail
d=results/desktop/kv-wide/four/launcher
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat on Linux

Follow the [earlier build steps](../README.md#repeat-the-native-comparisons) through the server copy. Keep `repo` set to that original source export. The measurement pins the exact server hash, a Linux AVX-512 VNNI host and CPUs 0, 2 and 4. From the repository root, apply both launcher changes in sequence.

~~~bash
set -euo pipefail
d=results/desktop/kv-wide/four/launcher
python3 scripts/fetch_desktop.py qwen3-4b
for release in "$d/../preset" "$d"; do
    gzip -dc "$release/release.patch.gz" | patch -d "$repo" -p1 -F0 --batch --forward -s
done
ln -s "$PWD/models" "$repo/models"
ln -s "$PWD/results" "$repo/results"
python3 -BS "$d/collect.py" --source "$repo"
python3 -BS "$d/chat.py" preflight --source "$repo"
out=$(mktemp -d)
export TMPDIR="$out"
for mode in auto avx2; do
    extra=()
    label=cli98-chat
    if [[ "$mode" == avx2 ]]; then extra=(--avx2); label=cli98-chat-avx2; fi
    taskset -c 0,2,4 python3 -BuS "$d/chat.py" run --source "$repo" "${extra[@]}" \
        --out "$out/$label.json" >"$out/$label.log" 2>&1
    python3 -BS "$d/chat.py" audit "${extra[@]}" --out "$out/$label.json" >"$out/$label.audit"
    cmp "$out/$label.log" "$out/$label.audit"
done
~~~
