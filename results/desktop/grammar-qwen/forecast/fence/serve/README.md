# Qwen JSON forecasts with an opening Markdown fence

[Measurements](summary.md) · [Launch hashes](launch.sha256) · [Statistics](captures.json) · [Native change](../README.md)

This comparison uses the [original Qwen protocol](../../serve/README.md), including its controller, prompts, score recording and four-round timing rotation. Qwen2.5 1.5B Q4_K_M starts each forward list with IDs `73594, 2236, 198, 9640, 262, 330`. The [piece checker](../pieces.py) can inspect these in the GGUF. Qwen3 0.6B Q8_0 starts its forward lists directly with a bracket.

The [collector](collect.py) compares every task against the corresponding [earlier capture](../../serve/summary.md) for the same processor settings. It checks prompt IDs, delivered IDs, text, stopping reason, all committed full-vocabulary score digests and answer grades. All settings without early guesses must keep identical proposal statistics. The clipped list deliberately stops after 27 tokens.

The original collector assumed every Qwen3 array started with a bracket. The reverse-order answer starts with a Markdown fence and two-space indentation. The updated check requires one extra 12-token attempt after the sixth ID in both early settings on that input. All 12 guesses must be rejected. Every other proposal in those two traces must match the earlier run. The direct model got the reverse-order question wrong, and the final answer remains wrong. This case only tests rollback.

A list enters the Qwen2.5 timing total only if it has the expected values in order, one per line, and both proposal methods contribute accepted tokens independently and together. Ratios compare uncached requests against the existing schema setting on a running CPU server. The ordinary constrained decoder supplies the reference answers and scores. Time to first visible output and the longest gaps between chunks capture the cost of larger verification batches.

## Verify saved runs

Run from the repository root with Python 3.11 or newer and GNU patch. Add `--complete` to require both automatic checks and the Qwen2.5 AVX2 check, plus Qwen2.5 timings if a list qualifies.

~~~bash
set -euo pipefail
d=results/desktop/grammar-qwen/forecast/fence/serve
python3 -BS "$d/../verify.py"
python3 -BS "$d/test_collect.py"
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat the captures

Use the [updated Linux build](../README.md) as `s` on a machine with AVX-512 VNNI and Linux CPUs 0, 2 and 4. Supply the expected GGUFs under the export’s `models` directory. The [published controller](../../serve/run.py) uses the CPU model directly. Run the final timing command only if the Qwen2.5 proof prints a nonempty eligibility list.

~~~bash
set -euo pipefail
d=results/desktop/grammar-qwen/forecast/fence
w=$(mktemp -d)
runner="$d/../serve/run.py"
pins="$w/launch.sha256"
sha=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
python3 -BS "$runner" prepare --source "$s" --server-sha "$sha" --pins "$pins"
run_json_case() {
    local tag=$1 model=$2 phase=$3
    local args=()
    if [[ $phase != proof ]]; then args+=(--proof "$w/schema111-$tag-proof.json"); fi
    taskset -c 0,2,4 python3 -BuS "$runner" "$phase" --model "$model" --source "$s" \
        --pins "$pins" "${args[@]}" --out "$w/schema111-$tag-$phase.json" >"$w/schema111-$tag-$phase.log" 2>&1
    cat "$w/schema111-$tag-$phase.log"
}
run_json_case q2 qwen2.5-1.5b proof
run_json_case q2 qwen2.5-1.5b avx2
run_json_case q3 qwen3-0.6b proof
if ! grep -Fxq 'Eligible []' "$w/schema111-q2-proof.log"; then run_json_case q2 qwen2.5-1.5b time; fi
~~~

Use the controller’s `audit` action with your own manifest, output file and corresponding proof to validate a new run. This archive is pinned to the recorded build.
