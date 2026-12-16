# Qwen3 0.6B long document chat with `--tuned-ops`

[Results and transcripts](summary.md) · [Launcher change](release.patch.gz) · [Source records](source.json.gz) · [Manual comparison](../../long/chat/README.md)

The preset requests paired AVX-512 attention, prefetch and the 8,192-key extension. After generation the launcher reports which features the server used on standard error. The answer stays on standard output. The [article](../../../experts.md) and question together take 5,242 tokens. The earlier manual command answered `50%`.

The [driver](preset.py) launches ordinary chat and then repeats it with `--tuned-ops`. Each process starts with an empty cache, mapped Q8_0 weights, three CPU workers, an 8,192-token context and a 256-token microbatch. The two launches must agree on the visible bytes, batch settings, token counts and finish reason. The summary lists each completed pair.

- Automatic dispatch must reproduce the manual result. The preset must log all three attention markers. Ordinary chat must log none.
- The fallback pair sets `LLMCPU_AVX512=0` and `LLMCPU_VNNI=0` at runtime on the same Linux executable. Both launches must omit the wide markers. Only the preset reports that paired attention stayed off. The summary also compares this pair’s answer to the manual output.

These checks cover one chat request. See the [separate server comparisons](../../long/serve/summary.md) for full vocabulary scores and timing.

## Verify offline

From the repository root, use Python 3.11 or newer and GNU patch. No weights or server are needed. The collector applies the patch to the archived originals, checks the resulting source digests against the launcher records, and regenerates every transcript and the results table. Add `--complete` to require both pairs.

~~~bash
set -euo pipefail
d=results/desktop/kv-wide/four/preset
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/collect.py"
~~~

## Repeat with the original Linux build

Follow the [parent build instructions](../README.md#repeat-the-native-comparisons) through the server copy. Keep `repo` pointing at that export. The driver requires the recorded executable digest, CPUs 0, 2 and 4, AVX-512 VNNI and the original Qwen3 0.6B Q8_0 file. Run from the checkout in the same Bash session.

~~~bash
set -euo pipefail
d=results/desktop/kv-wide/four/preset
python3 scripts/fetch_desktop.py qwen3-0.6b
gzip -dc "$d/release.patch.gz" | patch -d "$repo" -p1 -F0 --batch --forward -s
ln -s "$PWD/models" "$repo/models"
ln -s "$PWD/results" "$repo/results"
python3 -BS "$d/collect.py" --source "$repo"
export TMPDIR="$work"
out=$(mktemp -d)
for mode in automatic fallback; do
    opts=(--reference results/desktop/kv-wide/long/chat/raw/long94-chat-cache.json)
    if [[ "$mode" == fallback ]]; then opts=(--avx2); fi
    taskset -c 0,2,4 python3 -BuS "$d/preset.py" run --source "$repo" "${opts[@]}" \
        --out "$out/$mode.json" >"$out/$mode.log" 2>&1
    python3 -BS "$d/preset.py" audit "${opts[@]}" --out "$out/$mode.json" | cmp - "$out/$mode.log"
done
~~~
