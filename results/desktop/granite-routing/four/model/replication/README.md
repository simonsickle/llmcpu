# Four-worker timing replication

[Results by layout and series](summary.md) · [Original protocol](../README.md) · [Proofs](../raw/)

Two separate eight-pair series compare the prior schedule with Granite expert rows on each weight layout. The repeat uses fresh server processes and the same scored binaries, prompts, settings and measured runner as the original. This repeats timing on one Linux VM. It provides no independent hardware sample.

## Reason for the repeat

Brief static and fixture checks ran intermittently on guest CPU 1 from 21:18:19 through 21:19:44 UTC on 2026-12-15. This overlapped parts of both original series. CPU 1 was in the four-worker mask `0x1f`. Each check took less than a second. One mapped overlap around 21:18:42 used 0.229 CPU seconds over 0.272 seconds of elapsed time. The timing data cannot establish the effect on a particular request.

The original series ran mapped then repacked weights. The repeat reversed the layout order while keeping the same arm and request order within each layout. No other benchmarks, fixtures, tests or builds were run alongside the repeat. All original pairs remain in the [first study](../summary.md). Results are reported separately for each series.

## Reading the results

- `cold15x32` covers a fresh server's initial 15-token prompt with 32 output tokens. Model loading and fixture preparation are excluded. The OS may cache file contents. The remaining four individual rows use a warm server and label each request by prompt length and generation length.
- Four warm covers the 15 × 32, 15 × 64, 128 × 32 and 509 × 32 requests. All five includes the first request as well. These groups overlap. All five is one fixed mixture, with each request counted once per launch.
- Wall measures the complete request including prompt processing. After first subtracts the time through the first streamed token from each request. Each group sums its intervals before comparing the matching arms. Pauses between requests are excluded.
- Prior first and rows first split the pairs by server launch order. Rounds 1–4 and 5–8 split them by time. Each split has four pairs. Compare directions across orders and series before drawing conclusions. The order is balanced and deterministic.

Both arms see the same request order within each pair. Across pairs, launch order and request position vary together. For example, 128 × 32 always runs third or fourth in the warm sequence when the prior schedule launches first and first or second when the new schedule launches first. The splits cannot isolate either effect.

## Verify the replication

From the repository root with Python 3.11 or later, run the checks below. They require no model or native binaries. [The verifier](check.py) reuses [the parent archive check](../archive.py) for every proof and timing record. It requires exact proof links, transcripts, runner and executable identities, four-worker settings, kernel markers, delivered IDs and text digests, valid clocks and recomputed aggregates. It rejects reused launch clocks. The checksums bind the original reports, their associated logs and both repeat captures. A rerun is needed to observe the model executing.

~~~bash
d=results/desktop/granite-routing/four/model
python3 -BS "$d/archive.py" --complete
python3 -BS "$d/replication/check.py"
python3 -BS "$d/replication/test_replication.py"
(cd "$d/replication" && sha256sum -c SHA256SUMS)
~~~

## Collect another series

These commands require the same executable bytes as the original proof. Set `src` to the measured source export, `bin` to the location of the candidate executables and `upstream` to the directory containing the reference checker. Run the two layouts serially.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/granite-routing/four/model"
out=$(mktemp -d)
for layout in repack mapped
do
    name="$out/rows456-v2-time-$layout"
    taskset -c 0-4 python3 -BuS "$d/run.py" --repo "$src" --bin-dir "$bin" \
        --reference-dir "$upstream" --weights "$layout" --rounds 8 \
        --proof "$d/raw/rows456-v2-scores-$layout.json" --out "$name.json" > "$name.log" 2>&1
done
python3 -BS "$d/replication/check.py" --fresh "$out"
~~~

With newly compiled binaries, follow the [source build and scoring directions](../README.md#repeat-with-a-fresh-build) first. Run the timing command twice with unique output paths using the new proof for each layout. Check each report with `study.py` and its matching proof. The archive comparator requires the original proof hashes.

The one-time collector accepts `--archive DIR` to import the two complete timing reports and adjacent logs after validating both. It refuses to replace an existing archive.
