# Combined AVX-512 attention on uncached Qwen3 prompts

[Results and total request time](summary.md) · [Capture hashes](captures.json) · [Native build](../build.json)

This comparison measures the full change from ordinary attention. It uses two copies of one server executable with mapped Qwen3 0.6B Q8_0 weights and three CPU workers. A has all three switches unset. B requests all three optimizations.

| Switch on B | Work |
| --- | --- |
| `LLMCPU_FA512=1` | Widen independent outputs of the attention matrix products and omit padded query rows from scaling, softmax and row clearing. |
| `LLMCPU_FA512_PACK=1` | Transpose FP16 keys while converting them to FP32. |
| `LLMCPU_FA512_MASK=1` | Recognize fully visible and fully hidden mask tiles. |

The [shared protocol](../../../serve/README.md) runs one request at a time on CPUs 0, 2 and 4. Every prompt must process all 512, 2,048 or 4,096 IDs with zero reuse. Every answer must deliver four IDs without truncation. The automatic run requires all three first-use markers during initial prefill on B and none on A. The AVX2 control disables VNNI and AVX-512 on both servers and requires zero markers.

For each dispatch setting, the collector compares the 12 complete vocabulary row digests, prompt IDs, output IDs, text, stop reasons and cache work against the [mask run](../../serve/summary.md). It independently replays that comparison against the earlier [key packing](../../../pack/serve/summary.md) and [tiled product](../../../serve/summary.md) proofs. All three original score JSON hashes are recorded.

Timing requires the automatic score proof from this executable. Each prompt length has one warm-up per path and six measured pairs, three in each order. The client measures from submission through the first streamed ID and through the end of the four-token response. The report also sums each path's measured intervals over 18 requests. These times exclude server startup and tokenization. The comparison measures the combined effect of all three switches and the change to padded rows.

## Verify offline

Run these commands from the repository root with Python 3.11 or newer. Add `--complete --require avx2` to the collector to require all three captures.

~~~sh
set -eu
d=results/desktop/avx512/prompt-attention/mask/rows/serve
python3 -BS "$d/../verify.py"
python3 -BS "$d/test_rows.py" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat the comparison

Set `repo` to the candidate source export with the [pinned inputs](../after.sha256), `build/linux/bin/llama-server` and `models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf`. Use an otherwise idle Linux machine with the CPU IDs listed above.

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/mask/rows/serve
out=$(mktemp -d)
sha=$(sha256sum "$repo/build/linux/bin/llama-server" | cut -d' ' -f1)
args=(--repo "$repo" --server-sha "$sha" --pins "$d/after.sha256")
python3 -BS "$d/test_rows.py" --source "$repo" -v
capture() {
    local kind=$1 name=$2
    shift 2
    taskset -c 0,2,4 python3 -BuS "$d/rows.py" "$kind" "${args[@]}" "$@" \
        --out "$out/$name.json" >"$out/$name.log" 2>&1
    python3 -BS "$d/rows.py" audit "${args[@]}" "$@" --out "$out/$name.json" | cmp - "$out/$name.log"
}
capture check rows98-mapped-check
capture check rows98-mapped-avx2-check --avx2
capture time rows98-mapped-time --proof "$out/rows98-mapped-check.json"
~~~

The capture and audit commands accept a fresh build digest. The archive requires the published binary digest. For a new archive use `collect.py --initialize --add FILE.json` on the automatic score check with its adjacent log, then `--add` to append further reports. Use `--compare DIR` to compare uncompressed captures against the originals byte for byte.
