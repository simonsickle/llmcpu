# Direct MXFP4 decoding with AVX-512 VBMI

The [opt-in VBMI implementation](../README.md) matched the existing mapped row arithmetic on **1,380,188,160 FP32 outputs** across nine synthetic trials. It won **30 of 72 pairs**. All nine paired medians favored the existing kernel. The graph results support keeping the current default.

A single input took 40.033 ms with the current kernel and 40.959 ms with VBMI. The median of within-pair speedups was **0.9749×** with 3 wins in 8 pairs. With two inputs sharing three of their four experts, the corresponding figures were **0.9668×** and 3 wins in 8 pairs. Both comparisons changed direction with the measurement order. [All timings and order splits](tables.md) include the cases with disjoint or identical routes and the smaller working sets.

## What each graph measures

The [Linux benchmark](graph.cpp) replays the shapes of 24 GPT-OSS layers on three CPU workers. Each graph has 72 real GGML routed matrix operations. Every operation selects four 2,880 × 2,880 experts from 32 for each input. Gate and up projections share an activation across the four experts. Down projections have separate activations per route. The data is synthetic. The graph measures activation conversion, scheduling and matrix products. It omits loading a model, attention, expert nonlinearities, routing decisions, sampling and token delivery.

For two inputs, one shared expert needs a two-input product. An expert selected by just one input needs a single-input product. The [earlier GPT-OSS profile](../../avx512/profiles/gpt-oss-20b-mapped.json) reports 29,333,404,800 repeated adjacent routed bytes out of 39,340,339,200, close to 75%. The `pair3` trial fixes the overlap at three of four in every layer. Live routes vary.

* The distinct-weight trials visit a separate selected matrix for every projection and expert within a pass. One input uses 1,269,043,200 distinct weight bytes. With two inputs sharing three experts the figure is 1,586,304,000. These are logical working sets. The experiment has no hardware memory traffic counters.
* The hot trials reuse one set of four or five selected matrices across all 72 projections.
* The strip trial gives both kernels 64-row tickets. At three shared experts, that reduces two-input panel preparations from 38,880 to 9,720 per graph. The comparison tests VBMI under that schedule. A paired experiment varying only the schedule would be needed to attribute a speedup to ticket size.

The two kernels see the same weights, activation bytes and worker pool. The benchmark enables the candidate dispatch in both arms. The linker intercepts the two VBMI entry points and forwards arm 0 to the original row kernels and arm 1 to VBMI. This keeps the cost of the wrapper in both arms. Kernel markers show that the process reached the expected dispatch sites. Separate untimed passes count all calls and panel preparations for both activation variants and both arms before and after timing.

Every graph checks three distinct worker affinities on logical CPUs 0, 2 and 4. Each arm warms twice and times four passes, alternating the two seeded activation tensors. The process runs eight pairs per trial in ABBA and BAAB blocks. Output buffers are overwritten with a sentinel before every graph. After stopping the clock, the benchmark compares every output byte with a reference computed by the linked GGML MXFP4 row dot. Verification counts include the repeated inputs and untimed passes.

## Check the archive

From this directory, run the offline verifier and its negative controls with Python 3.11 or newer.

~~~sh
python3 -BS report.py
python3 -BS test_report.py
sha256sum -c SHA256SUMS
~~~

The [original launcher](graph.py) fingerprinted a plain unified diff. The [archived patch](../candidate.patch) uses Git headers. The [archive verifier](report.py) uses the [patch checker](../native/patches.py) to recover the original diff in memory and verifies the source and executable hashes saved in all ten reports. It recalculates dispatch counts, schedules and [tables](tables.md) from the original JSON. Repeating the numerical comparisons requires a fresh native run.

## Reproduce on Linux

From the repository root, set `W` to the absolute directory created by the [native build](../README.md). Its patched sources are in `$W/source` and its static b13171 GGML archives are under `$W/candidate`. The runner uses GNU link wrapping, AVX-512 VBMI and VNNI, and CPUs 0, 2 and 4. Reserve at least 3 GiB of free RAM and an executable temporary directory. The weights are generated locally.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/mxfp4-vbmi/graphs"
out=$(mktemp -d /tmp/llmcpu-vbmi.XXXXXXXX)
(cd "$W/source" && bash "$d/build-graph.sh" . "$W/candidate" "$out/graph")
run_vbmi_graph() {
    local name=$1
    shift
    taskset -c 0,2,4 python3 -BS "$d/graph.py" --binary "$out/graph" \
        --case "${name%%-*}" "$@" --out "$out/$name.json"
}
run_vbmi_graph pair3-smoke --hot --rounds 1 --reps 2
for name in single pair3 pair0 pair4; do run_vbmi_graph "$name"; done
run_vbmi_graph single-hot --hot
run_vbmi_graph pair3-hot --hot
run_vbmi_graph pair3-strip --strip 64
run_vbmi_graph pair1
run_vbmi_graph pair2
python3 -BS "$d/report.py" --replay "$out" > "$out/tables.md"
printf '%s\n' "$out/tables.md"
~~~

Fresh experiments use the local patch and executable fingerprints. The same executable must supply every trial in a replay. The [initial smoke check](raw/pair3-smoke.json) verifies both dispatch paths and contributes no performance estimate.
