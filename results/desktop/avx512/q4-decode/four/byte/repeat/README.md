# Does the byte-dot gain repeat?

The [first eight pairs](../summary.md) favored byte dots in five rounds on Qwen2.5 and four on Qwen3. That leaves room for effects from launch order and variable CPU load. This follow-up repeats the exact same two workloads twice on each of the same two models. It uses the same executable, drivers, input shapes, machine and CPU affinity as the first comparison. These repeats check consistency on that machine. They do not cover other prompts or other hardware.

## Decision rule

We set this rule after the first experiment and before collecting the additional times. Assess each model separately using only its **16 new pairs**. A is the current four-row AVX-512 kernel and B uses byte dot products. Generation is the sum of first-to-last token intervals on both requests. Complete time also includes prompt processing and the final stream event.

* The median paired generation ratio A/B must exceed 1.03, with at least 12 wins for B.
* The median must exceed one when A goes first and when B goes first.
* The ratio of summed generation times must exceed 1.01.
* The median paired complete ratio must exceed 1.015 and the ratio of summed complete times must exceed one.
* Neither individual request may have a median paired generation ratio below 0.97.

These are practical thresholds. CPU load can correlate adjacent observations. The second group repeats the same prompt order and server schedule as the first. We also report the combined record including the initial eight pairs. No result is dropped for being slow.

## Replay

From the repository root, verify the [parent study](../README.md) first. First run the offline tests. Once the [results directory](./) contains a summary, the replay below checks every raw record against its original AVX-512 and AVX2 diagnostics. It checks chronological order and reconstructs the table using the per-token clocks. Add `--complete` to require all four runs.

~~~bash
set -euo pipefail
d=results/desktop/avx512/q4-decode/four/byte
python3 -BS "$d/collect.py" --complete
(cd "$d/repeat" && sha256sum --quiet -c SHA256SUMS)
python3 -BS "$d/repeat/test_audit.py" -v
if [[ -s "$d/repeat/summary.md" ]]; then
    python3 -BS "$d/repeat/audit.py" | cmp - "$d/repeat/summary.md"
fi
~~~

## Repeat on Linux

After the [original build and diagnostics](../README.md#reproduce), keep the same `d`, `s`, `w` and `p`. On an idle host, use these commands for four new runs. Each has eight pairs. Local binaries can have different hashes, so keep these additional measurements separate from the archived replays.

~~~bash
set -euo pipefail
mkdir "$w/repeat"
for key in q2-1 q3-1 q3-2 q2-2; do
    model=${key%-*}
    prefix=$w/dot302-$model
    output=$w/repeat/$key
    refs=(--proof "$prefix-check.json" --fallback "$prefix-avx2.json")
    taskset -c 0,2,4 python3 -BuS "$d/gemv.py" time --source "$s" --pins "$p" \
        --model "$model" "${refs[@]}" --out "$output.json" >"$output.log" 2>&1
    python3 -BS "$d/gemv.py" audit --pins "$p" --out "$output.json" "${refs[@]}" | cmp - "$output.log"
done
~~~
