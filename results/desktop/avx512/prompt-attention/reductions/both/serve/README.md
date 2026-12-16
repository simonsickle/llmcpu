# Maximum and softmax reductions on uncached Qwen3 prompts

[Results](summary.md) · [Capture hashes](captures.json) · [Native build](../build.json) · [Source inputs](../after.sha256)

This study measures the incremental effect of enabling the two reductions together. Both paths use the same Linux server executable, mapped Qwen3 0.6B Q8_0 weights and three workers. Both request the [earlier combined prompt path](../../../mask/rows/serve/README.md) with `LLMCPU_FA512=1`, `LLMCPU_FA512_PACK=1` and `LLMCPU_FA512_MASK=1`.

| Operation | A | B |
| --- | --- | --- |
| [Maximum](../../max/README.md) | Ordinary ordered comparisons | `LLMCPU_FA512_MAX=1` with fallback for exceptional rows |
| [Softmax](../../softmax/README.md) | Ordinary AVX2 calculation | `LLMCPU_FA512_SOFTMAX=1` with the same order of eight-term groups and fallback for nonfinite or out-of-range differences |

The [driver](mathrows.py) uses the [shared prompt protocol](../../../serve/README.md). Two server processes take turns receiving uncached prompts of 512, 2,048 and 4,096 token IDs on Linux CPUs 0, 2 and 4. Every request evaluates all input IDs and delivers four output IDs. The automatic check requires product, packing and mask traces from both processes, plus maximum and softmax traces on B alone. The AVX2 control disables AVX-512 and VNNI on both processes and requires all five traces to be absent. Trace counts indicate first use in a process.

The [collector](collect.py) checks the complete vocabulary digest at each of 12 sampled positions. Each digest covers 151,936 FP32 values. The tokenized prompts, generated IDs, text, stopping conditions, cache work and all score digests must match the row-bound proof at the same dispatch setting. That collector replays the previous [mask](../../../mask/serve/summary.md), [key packing](../../../pack/serve/summary.md) and [tiled product](../../../serve/summary.md) comparisons. The archive records the original JSON hashes for all four controls.

Timing uses the automatic score proof from the same server binary. Each length has one warm-up pair and six measured pairs, three in each request order. The report gives server prompt time and client time to the first streamed ID and to the complete four-token response. The 18 measured requests on each path exclude server startup and tokenization. Timings describe the joint change. The individual numerical comparisons are [separate studies](../../README.md).

## Verify offline

Run the following from the repository root with Python 3.11 or newer. Add `--complete --require avx2` to the collector to require all three captures.

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/reductions/both/serve
python3 -BS "$d/test_mathrows.py" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat the comparison

Set `repo` to the source export with the four pinned source changes, `build/linux/bin/llama-server` and `models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf`. Use an otherwise idle Linux host with the required CPU IDs and AVX-512 VNNI.

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/reductions/both/serve
out=$(mktemp -d)
sha=$(sha256sum "$repo/build/linux/bin/llama-server" | cut -d' ' -f1)
args=(--repo "$repo" --server-sha "$sha" --pins "$d/after.sha256")
python3 -BS "$d/test_mathrows.py" --source "$repo" -v
capture() {
    local kind=$1 name=$2
    shift 2
    taskset -c 0,2,4 python3 -BuS "$d/mathrows.py" "$kind" "${args[@]}" "$@" \
        --out "$out/$name.json" >"$out/$name.log" 2>&1
    python3 -BS "$d/mathrows.py" audit "${args[@]}" "$@" --out "$out/$name.json" | cmp - "$out/$name.log"
}
capture check reduce102-mapped-check
capture check reduce102-mapped-avx2-check --avx2
capture time reduce102-mapped-time --proof "$out/reduce102-mapped-check.json"
~~~

A repeat run has its own timings and executable hash. The archive requires the published binary. In a fresh archive, use `collect.py --initialize --add FILE.json` for the automatic check with its adjacent console log. Append later captures with `--add`. The collector checks the prior archive and proposed additions before writing. It rejects unresolved failures and attempts to replace a report. Use `--compare DIR` to verify the stored JSON and logs against their original bytes.
