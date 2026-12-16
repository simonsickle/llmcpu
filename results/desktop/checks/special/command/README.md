# Does the special-token index shorten a chat launch?

[Results](summary.md) · [Statistics](captures.json) · [Vocabulary experiment](../README.md) · [Build link](link.json) · [Launch manifest](launch.sha256)

This test asks “What is the capital of France? Reply with the city name only.” It times the first byte of standard output and process exit. Both intervals start before Python launches. A two-token reply makes the cost of starting the server visible. This workload says little about long-answer throughput.

Each launch uses a fresh client and server on three Linux workers, logical CPUs 0, 2 and 4. The context holds 4,096 positions and the output limit is 48. Qwen3 0.6B uses the ordinary Q8_0 chat command and repacked weights. Qwen2.5 1.5B and Qwen3 4B use the mapped Q4_K_M presets with `--tuned-ops`. All three allocate KV pages on demand.

The [driver](start.py) runs the same launcher in both settings. The launcher selects its CPU options first. A passes `LLMCPU_SPECIAL_INDEX=0` to the server at process creation. B leaves the candidate index enabled. Setting the variable in the shell instead would also affect the launcher's automatic choices. An identical Python wrapper for both timed settings records the actual server flags, kernel markers and controls. Its work is included in the clock. The profiles must agree apart from the index switch and its marker.

## Correctness and timing

The two diagnostics use the normal AVX-512 dispatch and a separate AVX2 fallback. Both settings must match the [earlier short-chat check](../../../kv-wide/pages/command/summary.md) on each CPU path. The comparison covers the prompt length, generated token IDs, answer, stop reason and every vocabulary score digest. Paris and the end token account for 303,872 FP32 scores per setting. Only B may emit the index marker.

Timing requires both checks for that model. Eight pairs use AB, BA, BA, AB twice. Each timed command must print the same answer, stop naturally and report the expected kernel profile. The timed runs omit token and score tracing. File pages can remain warm after model verification or earlier commands. The [collector](collect.py) checks the diagnostic IDs and recomputes the launch intervals, wins and ratios separately from the driver's analysis.

The [build check](link.py) verifies that the chat server and the vocabulary checker both link the same static llama library. The library member must match the vocabulary object from the [original build](../build.json) byte for byte. The two executables have separate hashes. This study keeps the [original 358 source files](../source.sha256) and introduces no additional runtime change.

## Verify the archive

Use Python 3.11 or newer from the repository root. These checks need no executable or model. Add `--complete` to require all three models and both diagnostics plus timings for each. With the original Git history, `--history` also verifies the completed parent experiment and its source change. The [shared writer](../../../batching/prefix-blocks/dense/partial/collect.py) checks earlier captures before adding any new ones.

~~~bash
set -euo pipefail
d=results/desktop/checks/special/command
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_start.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on Linux

Use the [parent build instructions](../README.md#repeat-on-linux) through the Ninja build, keeping `s` set to the patched source directory. Keep the original GGUFs under its `models` link. Run on the CPU set above with no competing model processes. The launch manifest for this experiment hashes `llama-server`. The parent experiment hashes `check-desktop-logits` instead.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/checks/special/command"
work=$(mktemp -d)
cp "$d"/../{parent,source,after}.sha256 "$work/"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
pins="$work/launch.sha256"
for mode in prepare preflight; do
    python3 -BS "$d/start.py" "$mode" --source "$s" --server-sha "$server" --pins "$pins"
done
for tag in small q2 q3; do
    first="$work/start200-$tag"
    for phase in check avx2 time; do
        f="$first-$phase"
        cmd=(check)
        refs=()
        if [[ $phase == avx2 ]]; then cmd+=(--avx2); fi
        if [[ $phase == time ]]; then
            cmd=(time)
            refs=(--proof "$first-check.json" --fallback "$first-avx2.json")
        fi
        taskset -c 0,2,4 python3 -BuS "$d/start.py" "${cmd[@]}" --source "$s" --model "$tag" \
            --pins "$pins" --out "$f.json" "${refs[@]}" >"$f.log" 2>&1
        python3 -BS "$d/start.py" audit --pins "$pins" --out "$f.json" "${refs[@]}" | cmp - "$f.log"
    done
done
~~~

On the recording host, set `originals` to the directory containing the original JSON and log files. Running `python3 -BS "$d/collect.py" --source "$s" --history --complete --compare "$originals"` checks those files against the linked build and the published captures. A fresh run will have different clock readings and may have different binary hashes.
