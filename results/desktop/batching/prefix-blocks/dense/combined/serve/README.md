# Shared document prefixes on Qwen2.5 1.5B and Qwen3 4B

[Verified results](summary.md) · [Capture hashes and ratios](captures.json) · [Native build](../build.json) · [Earlier dense comparison](../../README.md)

Each request asks for a city, desk or team from the [fictional staff directory](../../../../../document-alignment/staff.csv). The fixture repeats 24 names in two branches and rotates the other fields. Three questions share at least 550 input IDs. Each question takes at most 850 IDs and generates exactly four greedy tokens. The test checks computation and output identity. It does not grade factual accuracy.

## What the measurements include

The [adapter](dense.py) reuses the [long-context launcher and audit](../../../long/requests/README.md) with a shorter fixture and the dense model selector. It checks the original helper digests before adapting the launcher in memory. The server maps one pinned Q4_K_M GGUF, uses one 2,048-token slot, 256-token microbatches and three workers on Linux CPUs 0, 2 and 4. Each arm starts a separate server. Only one server and one HTTP request run at a time.

| Arm | Launcher and cache behavior |
| --- | --- |
| Fresh | Use the same one-slot queue, remove both block selectors and process every input ID. |
| Recompute | Run the batch argument parser with `--recompute-prefix`. Keep block support active and process every input ID. |
| Reuse | Run the parser with `--reuse-prefix`. Save only complete 256-token blocks shared by consecutive prompts. |

The two block arms use the real raw JSON Lines parser, input queue and tokenization. All three use the [same streaming transport](../../../run.py) in place of the ordinary completion call. It ignores EOS and returns token IDs so the audit can compare exactly the same positions. A hit cannot include the final input token or any answer token. The [independent check](../../../audit.py) recomputes credit and verifies slot positions, operation traces and delivery order.

The score run checks the SHA-256 digest of each 151,936-entry FP32 vocabulary row before sampling, plus token IDs, text and prompt accounting. Twelve rows cover **1,823,232 FP32 values per arm**. The AVX2 control disables AVX-512 and VNNI on the same executable and checks against its own fresh reference. Its input IDs must match the automatic run. Each run checks the server and GGUF digests, launcher sources, flags, slot capabilities, affinity and process exit.

Timing uses the exact bytes of the automatic score report. It disables score tracing and requires identical input IDs, generated IDs and text. Four pairs run in order AB, BA, BA, AB with A for recompute and B for reuse. Each queue clock begins after server readiness and the first slot check. It includes tokenization, the initial prompt, both follow-ups, streaming and in-memory output handling. Model loading, setup and shutdown are separate. The report lists both order splits and all paired ratios. These are warm-process queue measurements.

## Verify offline

From the repository root with Python 3.11 or newer, run the following without a model or executable. The archive checks both the JSON and its exact console transcript and recomputes every table entry. Add `--complete` to require automatic checks and timing for both models, and `--require avx2` for both fallback checks.

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/dense/combined/serve
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/collect.py"
python3 -BS "$d/test_dense.py" -v
python3 -BS "$d/test_collect.py" -v
~~~

Pass `--source` to `test_dense.py` with the corresponding source export for a simulated CLI run. Without that argument the CLI test is skipped.

## Repeat on Linux

Set `source` to the matching [source export](../README.md), with the bundled model files under `models`, and `binary` to its normal CPU server. Use an AVX-512 VNNI machine with the indicated CPU IDs and no competing measurements. Run from the repository root. Keep the output files from both commands together.

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/dense/combined/serve
out=$(mktemp -d)
opts=(--repo "$source" --binary "$binary" --pins "$d/after.sha256" --server-sha "$(sha256sum "$binary" | cut -d' ' -f1)")
python3 -BS "$d/test_dense.py" --source "$source" -v
for name in q2 q4; do
    model=qwen2.5-1.5b
    if [[ $name == q4 ]]; then model=qwen3-4b; fi
    for phase in check avx2-check time; do
        f="$out/dense98-$name-$phase"
        action=check
        flags=()
        if [[ $phase == avx2-check ]]; then flags=(--avx2); fi
        if [[ $phase == time ]]; then
            action=time
            flags=(--proof "$out/dense98-$name-check.json")
        fi
        taskset -c 0,2,4 python3 -BuS "$d/dense.py" "$action" "$model" "${opts[@]}" \
            "${flags[@]}" --out "$f.json" >"$f.log" 2>&1
        python3 -BS "$d/dense.py" audit "$model" "${opts[@]}" "${flags[@]}" --out "$f.json" | cmp - "$f.log"
    done
done
~~~

For the original build only, the collector accepts new score and timing reports with `--add` followed by the named JSON paths. Add `--initialize` for a new archive. The first report for each model must include its automatic score proof. The collector refuses changed replacements. The optional `--compare` directory must contain the original bytes including timestamps.
