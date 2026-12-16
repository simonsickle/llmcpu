# Skipping uniform mask conversion during Qwen3 prefill

[Results](summary.md) · [Capture hashes](captures.json) · [Native build](../build.json)

Can a CPU spend less time converting masks during long prompts? A full 64-key tile can be entirely visible or entirely hidden. An AVX-512 bit check identifies masks filled with positive zero or negative infinity. Fully hidden tiles can be skipped. Visible tiles add zeros directly to preserve signed-zero behavior. Mixed masks, negative zero and other values keep the original conversion.

Two Linux servers use the same binary with `LLMCPU_FA512=1 LLMCPU_FA512_PACK=1`. Only B sets `LLMCPU_FA512_MASK=1`. The [prompt protocol](../../serve/README.md) uses mapped Qwen3 0.6B Q8_0 weights, three workers pinned to CPUs 0, 2 and 4, one 8,192-token slot, FP16 keys and values and 256-token microbatches. All 512, 2,048 or 4,096 prompt IDs must be processed afresh on every request.

Both servers must emit the packing marker before the matrix product marker during the initial prefill. The mask marker must appear once on B in that same prefill. Workers can encounter a uniform mask at different times, so the check accepts any of the three positions relative to the other markers. The AVX2 control disables VNNI and AVX-512 and must emit none of these markers.

Each score check must reproduce the [tiled product](../../serve/captures.json) and [packed key](../../pack/serve/captures.json) runs at the same dispatch setting. It compares all 12 vocabulary row digests, every streamed token ID, text, stop reasons and cache work. The archive records both original JSON digests. Timing needs the exact automatic score report from this binary and disables full-vocabulary hashing. One warm-up per server and prompt length precedes six matched pairs with three pairs in each order. The primary measure is server prompt time. The report also includes time to the first streamed token and the full four-token response.

## Verify offline

From the repository root with Python 3.11 or newer, run the commands below. The collector replays both earlier archives as well. Use `--complete --require avx2` to require all three captures.

~~~sh
set -eu
d=results/desktop/avx512/prompt-attention/mask/serve
python3 -BS "$d/../verify.py"
python3 -BS "$d/test_mask.py" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat the requests

Use an otherwise idle Linux machine with the CPU IDs above. Set `repo` to the source export with the [pinned native inputs](../after.sha256), `build/linux/bin/llama-server` and `models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf`.

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/mask/serve
out=$(mktemp -d)
sha=$(sha256sum "$repo/build/linux/bin/llama-server" | cut -d' ' -f1)
args=(--repo "$repo" --server-sha "$sha" --pins "$d/after.sha256")
python3 -BS "$d/test_mask.py" --source "$repo" -v
capture() {
    local kind=$1 name=$2
    shift 2
    taskset -c 0,2,4 python3 -BuS "$d/mask.py" "$kind" "${args[@]}" "$@" \
        --out "$out/$name.json" >"$out/$name.log" 2>&1
    python3 -BS "$d/mask.py" audit "${args[@]}" "$@" --out "$out/$name.json" | cmp - "$out/$name.log"
}
capture check mask98-mapped-check
capture check mask98-mapped-avx2-check --avx2
capture time mask98-mapped-time --proof "$out/mask98-mapped-check.json"
~~~

For the exact published binary, start a fresh archive with `collect.py --initialize --add FILE.json` on the automatic check. Append additional reports with `--add`. Each JSON needs its adjacent console log. Use `--compare DIR` to check the original files byte for byte. The capture and audit commands also accept the SHA-256 of a new local build.
