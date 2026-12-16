# AVX-512 key packing during Qwen3 prefill

[Results](summary.md) · [Capture hashes](captures.json) · [Native build](../build.json) · [Earlier tile measurements](../../serve/summary.md)

Both Linux servers run tiled attention with `LLMCPU_FA512=1`. B also sets `LLMCPU_FA512_PACK=1` to transpose blocks of 64 FP16 keys while converting them to FP32. This comparison measures the additional transpose change at fixed matrix kernels.

The [original protocol](../../serve/README.md) specifies the three uncached directory questions, Qwen3 0.6B Q8_0 file, three workers on CPUs 0, 2 and 4, FP16 KV cache and 256-token microbatches. The first tile marker must appear on both servers during initial prefill. B must also emit its key transpose marker immediately before the first tile marker in the score and delivery trace. Neither marker may appear when VNNI and AVX-512 are switched off.

For each dispatch setting, the collector requires the [earlier score capture](../../serve/captures.json) with the same input IDs, all 12 pre-sampling score-vector digests, all four tokens and response text per question, stop reasons and cache work. The timing run requires its own exact automatic proof. It measures six pairs at each length after one warm-up per server. Ratios divide A by B. The primary time is prompt processing reported by the server. Client intervals also cover the first streamed ID and the whole request.

## Verify offline

From the repository root, use Python 3.11 or newer. Add `--complete --require avx2` to the collector when all three captures are present.

~~~sh
set -eu
d=results/desktop/avx512/prompt-attention/pack/serve
python3 -BS "$d/../verify.py"
python3 -BS "$d/test_pack.py" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat the requests

Set `repo` to the source export with the [two pinned inputs](../after.sha256), `build/linux/bin/llama-server` and `models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf`. Run the following on an otherwise idle machine with the CPU IDs listed above.

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/pack/serve
out=$(mktemp -d)
sha=$(sha256sum "$repo/build/linux/bin/llama-server" | cut -d' ' -f1)
args=(--repo "$repo" --server-sha "$sha" --pins "$d/after.sha256")
python3 -BS "$d/test_pack.py" --source "$repo" -v
capture() {
    local kind=$1 name=$2
    shift 2
    taskset -c 0,2,4 python3 -BuS "$d/pack.py" "$kind" "${args[@]}" "$@" \
        --out "$out/$name.json" >"$out/$name.log" 2>&1
    python3 -BS "$d/pack.py" audit "${args[@]}" "$@" --out "$out/$name.json" | cmp - "$out/$name.log"
}
capture check pack97-mapped-check
capture check pack97-mapped-avx2-check --avx2
capture time pack97-mapped-time --proof "$out/pack97-mapped-check.json"
~~~

The collector shares the [previous writer](../../serve/collect.py). Start a new archive with `--initialize --add FILE.json` on its automatic check. Append new captures with `--add`. Each capture needs its adjacent console log. `--compare DIR` compares every archived byte against the original uncompressed JSON and logs. The archive requires the published server digest. A fresh local build can use its own digest with the capture and audit commands.
