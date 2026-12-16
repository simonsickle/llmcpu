# Scaling the score product before storing it

[Results](summary.md) · [Source changes](../after.sha256) · [Server identity](../build.json) · [Original capture hashes](captures.json)

This check isolates the cost of storing and rereading unscaled scores on fully visible 64-key tiles. Both servers use the same Linux executable, mapped Qwen3 0.6B Q8_0 file and three workers on CPUs 0, 2 and 4. The common settings are `LLMCPU_FA512=1`, `LLMCPU_FA512_PACK=1`, `LLMCPU_FA512_MASK=1`, `LLMCPU_FA512_MAX=1` and `LLMCPU_FA512_SOFTMAX=1`.

* A sets `LLMCPU_FA512_SCORES=0` and runs the [existing operations](../../reductions/both/serve/README.md).
* B sets `LLMCPU_FA512_SCORES=1` to start eligible score products at zero, scale each result and add the visible mask before storing the panel. Hidden or partially masked tiles keep the original handling.

The [driver](scores.py) uses the [same prompt protocol](../../serve/README.md) for 512, 2,048 and 4,096 input IDs. Caching is disabled. Each request returns four IDs. The automatic check requires the new first-use trace only on B. Both processes must report the other five prompt operations. The separate AVX2 check disables AVX-512 and VNNI on both processes and requires all six traces to be absent.

The two paths must agree on every prompt ID, output ID, text, stop condition, prompt token count and full score-vector digest. Each dispatch setting also has its own [reference](../../reductions/both/serve/summary.md). Comparing the 12 vectors covers 1,823,232 FP32 values per path. The [collector](collect.py) verifies the reference and all four earlier studies against their own source records and console logs.

The timing phase requires the automatic proof from the same executable and omits score logging. Each length has one warm-up pair and six measured pairs, three with A first and three with B first. The clocks measure prompt processing, time to the first streamed ID and time through delivery of the complete four-token response. These intervals exclude tokenization and server launch.

## Verify offline

Run from the project root with Python 3.11 or newer. The tests use historical captures in memory and intercept process creation. Only actual launches produce measurements.

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/scores/serve
python3 -BS "$d/test_scores.py" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

To require both dispatch checks and the timing phase, add `--complete --require avx2` to the collector.

## Repeat on Linux

Use an idle AVX-512 VNNI host with CPUs 0, 2 and 4 available. Set `repo` to the checked source export containing its launcher, `build/linux/bin/llama-server` and `models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf`. The following compares on the rebuilt executable and writes a fresh set of records.

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/scores/serve
out=$(mktemp -d)
sha=$(sha256sum "$repo/build/linux/bin/llama-server" | cut -d' ' -f1)
args=(--repo "$repo" --server-sha "$sha" --pins "$d/after.sha256")
python3 -BS "$d/test_scores.py" --source "$repo" -v
capture() {
    local kind=$1 name=$2
    shift 2
    taskset -c 0,2,4 python3 -BuS "$d/scores.py" "$kind" "${args[@]}" "$@" \
        --out "$out/$name.json" >"$out/$name.log" 2>&1
    python3 -BS "$d/scores.py" audit "${args[@]}" "$@" --out "$out/$name.json" | cmp - "$out/$name.log"
}
capture check score107-mapped-check
capture check score107-mapped-avx2-check --avx2
capture time score107-mapped-time --proof "$out/score107-mapped-check.json"
~~~

A rebuilt server can have a different digest. The published collector expects the archived build. For a fresh directory carrying the original build identities and scripts, start with `collect.py --initialize --add FILE.json` for the automatic check. Add subsequent runs with `--add`. The adjacent log must match the complete offline audit. The collector refuses unresolved rejections or attempts to replace a capture. Use `--compare DIR` to verify exact original JSON and console bytes.
