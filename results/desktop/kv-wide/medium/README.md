# Pairing Qwen3 attention from 1,025 keys

[Measurements](summary.md) · [Statistics and digests](captures.json) · [Build receipt](build.json) · [Source change](release.patch.gz)

Can two query heads sharing a key/value head save time at shorter context lengths? The paired AVX-512 kernel converts each shared FP16 key and value for both queries while preserving each query's accumulation order. This comparison measures the effect on generating 32 tokens with Qwen3 0.6B at three prompt lengths.

A and B run the same Linux binary with mapped Q8_0 weights, a single 2,048-token slot, FP16 keys and values, and three workers on logical CPUs 0, 2 and 4. Both enable `LLMCPU_KV512=1`, `LLMCPU_KV512_PREFETCH=1` and `LLMCPU_KV512_LONG=1`. A retains the 2,049-key threshold. B also sets `LLMCPU_KV512_MID=1`. The new range requires one query position, 16 query heads, eight key/value heads, width 128 and three workers. For 1,025 through 2,048 physical cache positions, the mask at zero-based index 1,024 must be positive zero. Padding alone cannot trigger the kernel. The existing rules above 2,048 are unchanged.

The [native checks](native.py) exercise masked positions, padded lengths and stride changes in 17 tests of worker partial sums. Twelve complete [attention graphs](partial.cpp) compare 2,048 FP32 values each across six settings. These include runtime and compile-time AVX2 fallbacks and the Microsoft x64 calling convention on Linux. The [transcript](native.log) records the controls. The [build check](build.py) verifies the attention unit's dependencies and the presence of the new control and trace strings in both the object and the linked server. The model runs require the Q8_0 AVX-512 VNNI kernel and the tiled AVX-512 prompt path with key packing and mask handling.

## Work and measurements

The [driver](medium.py) constructs fixed inputs from the [earlier Qwen3 token bank](../long/serve/README.md). Branches at multiples of 256 force known cache rollbacks. One server stays resident per setting and only one handles a request at a time. The table shows the setup requests for each setting, in order.

| Request | Prompt IDs | Cached IDs | Newly evaluated IDs |
| --- | ---: | ---: | ---: |
| Cross the threshold | 1,023 | 0 | 1,023 |
| Extend | 1,025 | 768 | 257 |
| Warm replay | 1,025 | 1,024 | 1 |
| Extend | 1,537 | 1,024 | 513 |
| Warm replay | 1,537 | 1,536 | 1 |
| Extend | 1,793 | 1,536 | 257 |
| Warm replay | 1,793 | 1,792 | 1 |

Each request returns 32 greedy IDs with natural stops disabled. On the first request the first single-token decode step sees 1,024 keys. Only B may report pairing and prefetch, starting on the next step at 1,025. The score check verifies this transition against the ordered slot and delivery log. It compares IDs, response bytes and all 151,936 FP32 scores by digest at each of 224 output positions, covering 34,033,664 scores per setting. This verifies equivalence on the workload. It does not measure answer quality.

Timing requires the exact score-check record and disables score and delivery logging. Immediately after each warm replay, eight pairs repeat that prompt in AB, BA, BA, AB, BA, AB, AB, BA order. Every timed request evaluates one prompt token and reuses the rest. The primary interval covers 31 generation steps between the first and last streamed tokens. The other clocks cover first-token latency, full HTTP request time and server-reported decode time. The summary includes individual paired ratios, medians by order and the ratio of total times at each length. Server startup and setup requests are excluded from the timing comparisons.

## Check the archive offline

Use Python 3.11 or later from the repository root. Keep the earlier reference archives in place. The [collector](collect.py) uses the [shared archive writer](../../batching/prefix-blocks/dense/partial/collect.py), rechecks the emitted console transcripts, verifies the prompt work and reconstructs ratios and wins from original clocks. Add `--complete` to require the timing run too. In the original Git history, add `--history` to check the 358 [parent files](parent.sha256) at the [measured revision](base.txt) and verify that the [patch generator](patch.py) and recorded patch yield identical [changed files](after.sha256).

~~~bash
set -euo pipefail
d=results/desktop/kv-wide/medium
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_medium.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Reproduce the comparison

Start with the [Linux build prerequisites](../../../../DESKTOP.md#linux-x86-64), llama.cpp b13171 at `.deps/llama.cpp`, `models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf` and an idle x86-64 host supporting AVX-512 VNNI on logical CPUs 0, 2 and 4. Keep enough memory available for two servers. Build in a new directory. The executable digest may depend on the compiler and build path, so generate a fresh launch manifest and keep it with the new measurements.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/kv-wide/medium"
w=$(mktemp -d)
s="$w/src"
mkdir -p "$s/.deps"
git archive "$(cat "$d/base.txt")" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/.deps/llama.cpp" "$s/.deps/llama.cpp"
ln -s "$PWD/models" "$s/models"
(cd "$s" && sha256sum -c --quiet "$d/parent.sha256")
gzip -dc "$d/release.patch.gz" | git -C "$s" apply --no-index --whitespace=error-all -
(cd "$s" && sha256sum -c --quiet "$d/source.sha256")
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ninja -C "$s/build/linux" -j3 llama-server fit-screen
python3 -BS "$d/native.py" --source "$s" | cmp - "$d/native.log"
cp "$d"/{before,after,parent,source}.sha256 "$w/"
gzip -dc "$d/release.patch.gz" >"$w/release.patch"
python3 -BS "$d/build.py" --files "$w" --source "$s" >"$w/build.json"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
for action in prepare preflight; do
    python3 -BS "$d/medium.py" "$action" --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
done
for phase in check time; do
    run="$w/mid204-$phase"
    extra=()
    if [[ $phase == time ]]; then extra=(--proof "$w/mid204-check.json"); fi
    taskset -c 0,2,4 python3 -BuS "$d/medium.py" "$phase" --source "$s" --pins "$w/launch.sha256" \
        --out "$run.json" "${extra[@]}" >"$run.log" 2>&1
    python3 -BS "$d/medium.py" audit --pins "$w/launch.sha256" --out "$run.json" "${extra[@]}" | cmp - "$run.log"
done
~~~

To try the experimental path in the patched tree, run the following after building. Explicit `--tuned-ops` requests the paired kernel and prefetch when an environment override is present. Continue the chat until the conversation exceeds 1,024 tokens. For the controlled comparison use the fixed requests above.

~~~bash
LLMCPU_KV512_MID=1 python3 -BS "$s/scripts/local.py" qwen3-0.6b --tuned-ops \
    --ctx 2048 --threads 3 --batch-threads 3 --weights mapped
~~~
