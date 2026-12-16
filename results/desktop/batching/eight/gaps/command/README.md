# Grouping separated chat requests on CPU

[Results](summary.md) · [Original workload](../natural/README.md) · [Build receipt](build.json) · [Source patch](release.patch.gz)

When requests finish at different times, the remaining active slots can have holes between them. The optional `--slot-gaps` mode lets the scheduler group those rows while keeping each request's attention cache separate. It requires the bundled server and selects eight slots, 256 positions per slot, three workers and repacked weights. Use `granite-moe` or `qwen3-0.6b`. Omit prefix reuse options.

~~~bash
python3 scripts/batch_prompts.py granite-moe questions.jsonl --slot-gaps
~~~

The launcher checks that all slots advertise `rows-v3`. After a queue, stderr reports whether the server actually used indexed attention. A short queue can finish without forming a separated group. The ordinary eight-slot comparison uses `--slots 8 --ctx 256 --threads 3 --weights repack` instead.

## What the checks cover

The CLI parses the JSONL queue, starts the server and checks the slot policy. The test substitutes the [earlier HTTP scheduler](../natural/bench.py) for `batch_prompts.process` so the clients, clocks and reuse probes stay comparable. Both arms add `--metrics --no-log-prefix --no-log-timestamps`. Only the score checks use `LLMCPU_TEST_IDS` and `LLMCPU_TEST_SLOT_LOGITS`. The verifier adjusts the pinned workload's expected server flags, environment and CPU instruction checks for this launcher.

The [controller](gaps.py) uses the command's launcher and checks the live slot policy and first-use marker. It replays [32 short chats](../natural/check.py), including both EOS and length stops. Each queue starts and ends with eight probes. For each CPU setting it checks both pools against one-slot execution on token IDs, stop reasons, text digests and complete FP32 vocabulary score digests. The automatic AVX-512 VNNI run must also match the [earlier records](../natural/summary.md). The restricted AVX2 run uses its own serial reference on the same host.

Timings require both score checks for the model, launch manifest and binary. They use automatic dispatch without full score tracing and verify every response. Six pairs run in AB, BA, BA, AB, BA, AB order. A uses the ordinary pool. B selects indexed attention. The queue rotates between two-pair blocks. Wall time covers the eight-client barrier to the last response, excluding server startup, tokenization and probes. Request latency starts at HTTP submission. Completion time includes the wait for a free slot. The [individual records](captures.json) include every pair ratio. These small queues measure one host and worker placement. They provide no comparison with GPU inference.

## Verify offline

The launcher starts with the [352 historical source paths](../../../prefix-blocks/dense/partial/launch.sha256) and checks `scripts/table_prompts.py` and `tests/test_table_prompts.py` against their [published hashes](../../../prefix-blocks/dense/long/focus/after.sha256). The three gap scheduler files bring this trial to 357 source paths. It checks every path, excluding the server and driver from these counts.

Use Linux with Python 3.11 or newer from the repository root. Add `--complete` to require both models and all six records. Add `--history` in the original Git history to verify [all 354 base files](parent.sha256) at [the recorded revision](base.txt). This also checks that applying the recorded patch and independently [regenerating it](patch.py) from [the previous implementation](../gapsafe62/) both produce the [same twelve files](after.sha256). The [collector](collect.py) uses the [existing archive writer](../../../prefix-blocks/dense/partial/collect.py).

~~~bash
set -euo pipefail
d=results/desktop/batching/eight/gaps/command
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/test_gaps.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Reproduce on Linux

Start with the [desktop prerequisites](../../../../../../DESKTOP.md), the two original models under `models` and llama.cpp b13171 checked out at `.deps/llama.cpp`. Use a host with AVX-512 VNNI and logical CPUs 0, 2 and 4 available. Generated sources can include absolute paths, so a new build can have different hashes. Keep the new launch manifest with its own records.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/eight/gaps/command"
dense="$d/../../../prefix-blocks/dense"
w=$(mktemp -d)
s="$w/src"
mkdir -p "$s/.deps"
git archive "$(cat "$d/base.txt")" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/.deps/llama.cpp" "$s/.deps/llama.cpp"
ln -s "$PWD/models" "$s/models"
(cd "$s" && sha256sum -c --quiet "$d/parent.sha256")
gzip -dc "$d/release.patch.gz" | git -C "$s" apply --no-index --whitespace=error-all -
(cd "$s" && sha256sum -c --quiet "$d/source.sha256")
python3 -BS "$dense/long/fixture.py" "$dense/combined/fixture.cpp" "$w/fixture.cpp"
python3 -BS "$d/native.py" --source "$s" --fixture "$w/fixture.cpp" | cmp - "$d/native.log"
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ninja -C "$s/build/linux" -j3 llama-server
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
cp "$d"/{parent,source,after}.sha256 "$w/"
python3 -BS "$d/gaps.py" prepare --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
python3 -BS "$d/gaps.py" preflight --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
for tag in granite q3; do
    args=(--model "$tag" --source "$s" --pins "$w/launch.sha256")
    cmd=(taskset -c 0,2,4 python3 -BuS "$d/gaps.py")
    f="$w/gap123-$tag"
    "${cmd[@]}" check "${args[@]}" --out "$f-check.json" >"$f-check.log" 2>&1
    "${cmd[@]}" check "${args[@]}" --avx2 --out "$f-avx2.json" >"$f-avx2.log" 2>&1
    refs=(--proof "$f-check.json" --fallback "$f-avx2.json")
    "${cmd[@]}" time "${args[@]}" "${refs[@]}" --out "$f-time.json" >"$f-time.log" 2>&1
    python3 -BS "$d/gaps.py" audit --pins "$w/launch.sha256" "${refs[@]}" --out "$f-time.json" | cmp - "$f-time.log"
done
~~~
