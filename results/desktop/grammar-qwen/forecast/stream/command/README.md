# Selecting a draft limit for JSON lists

[Results](summary.md) · [Launcher change](release.patch.gz) · [Driver](caps.py) · [Deployment](launch.sha256)

With `--schema-forecast`, use `--draft-tokens 15` for an early list guess and short batches. Use `31` or `63` to allow longer guesses as the output aligns with the source list. Omitting the limit selects 63. Every token is checked by the target model. The [running-server comparison](../summary.md) measures the tradeoff between completion time and pauses in streamed text.

## What ran

For each model the driver requests the same ordered list of 24 names with the [string array schema](../../../../../../tests/qwen/string-list.json). The tests use mapped Qwen2.5 1.5B Q4_K_M or Qwen3 0.6B Q8_0, 2,048 positions, a 512-token microbatch and three workers on Linux logical CPUs 0, 2 and 4. The [server binary](../../../../batching/prefix-blocks/dense/partial/launch.sha256) stays fixed. Only the [launcher and its tests](after.sha256) change.

* Three diagnostic runs check the full vocabulary at each committed position, including the final decision. The [earlier width study](../stream.py) supplies the direct decoding reference, proposal traces and score digests. A short question before and after the list checks state reset.
* Four fresh command launches use explicit limits of 15, 31 and 63, then the default. The [command observer](../../command/command.py) checks output, proposal traces, stop reason and work against the diagnostics. The default and explicit 63-token commands use the same score reference.
* The [collector](collect.py) independently derives the expected counts from [the earlier records](../captures.json). It uses the [original archive writer](../../../../batching/prefix-blocks/dense/partial/collect.py) to compare raw bytes and rebuild the table and checksums. This study checks correctness only.

## Verify offline

Run from the project root with Python 3.11 or later. No model or executable is needed. Add `--complete` to require both reports. Add `--history` in a checkout containing the [base commit](base.txt) to reconstruct the two files from both the [generator](patch.py) and the archived patch.

~~~bash
set -euo pipefail
d=results/desktop/grammar-qwen/forecast/stream/command
python3 -BS "$d/test_caps.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat on the capture host

Set `s` to an absolute path to a fresh source export at the base revision. Provide the same GGUFs and the original Linux executable at `$s/build/linux/bin/llama-server`. The driver checks its exact digest. A new build can have a different digest.

~~~bash
set -euo pipefail
d=results/desktop/grammar-qwen/forecast/stream/command
w=$(mktemp -d)
gzip -dc "$d/release.patch.gz" | patch -d "$s" -p1 -F0 --batch --forward -s
python3 -BS "$d/caps.py" prepare --source "$s" --pins "$w/launch.sha256"
cmp "$d/launch.sha256" "$w/launch.sha256"
for tag in q2 q3; do
    model=qwen2.5-1.5b
    if [[ $tag == q3 ]]; then model=qwen3-0.6b; fi
    file="$w/caps122-$tag-check"
    taskset -c 0,2,4 python3 -BuS "$d/caps.py" check --model "$model" --source "$s" \
        --pins "$w/launch.sha256" --out "$file.json" >"$file.log" 2>&1
    python3 -BS "$d/caps.py" audit --pins "$w/launch.sha256" --out "$file.json" | cmp - "$file.log"
done
~~~
