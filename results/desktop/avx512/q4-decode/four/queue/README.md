# Sharing Q4_K output rows between CPU workers

[Results](summary.md) · [Individual ratios](captures.json) · [Tested patch](release.patch.gz) · [Build receipt](build.json)

When a projection gives each CPU worker a single strip of rows, the next operation waits for the slowest worker. Here the workers start with one smaller strip each. Any worker that finishes can take the next strip from GGML’s counter. A smaller job can reduce idle time, but more claims and repeated input preparation cost time.

This experiment uses the [same four-row AVX-512 VNNI kernel](../README.md) in both settings.

* A sets `LLMCPU_Q4_GEMV4=1` and leaves the strip assignment fixed.
* B also sets `LLMCPU_Q4_QUEUE=1` to share eligible work. No Q6_K change is enabled.

The [scheduler](patch.py) handles dense, contiguous projections with one input and mapped Q4_K weights. It requires a worker pool with at least two workers, a width of 4–64 quantization blocks, at least 256 rows per worker, a multiple of 16 rows and a 32-byte-aligned output. Each job owns up to 128 rows. Interior cuts fall on 64-byte output boundaries so adjacent workers do not share an output cache line. The scheduler stays off for NUMA mode, repacked weights, routed experts, prompt groups and AVX2.

## Checks before timing

The [native tests](native.py) exercise 15 control settings including disabled kernels and invalid values. They check the queue counter, row coverage, guard values, concurrent graph execution and agreement with stock dot products. A separate AVX2-only compilation verifies that the queue marker and four-row call are absent from the restricted objects. The [build checker](build.py) records the generated files, compiler commands, object hashes and the two binaries. It checks the queue marker in both programs and requires fresh objects for the dispatcher, matrix code and tests.

The [driver](schedule.py) launches Qwen2.5 1.5B and Qwen3 4B with their original Q4_K_M GGUFs. It checks the CPU controls, activation markers, prompts, output IDs, text, stop reasons and full vocabulary score digests. Both settings must also match the [previous checks](../summary.md) on the same CPU path. The AVX2 control on this host covers the arithmetic warm-up and the shorter question. The automatic check covers all three requests. Both score checks must pass for that model and build before timing.

## What the clocks cover

Each launch uses a fresh server, one 2,048-token slot and three workers on Linux CPUs 0, 2 and 4. The model answers a warm-up question, explains a CPU cache in 48 tokens and writes a 64-token newsletter update. The last two questions switch order in even pairs. Their fixed output limits ignore EOS and can truncate the responses. Timed answers must match the automatic score check with full score logging disabled.

There are six pairs per model in AB, BA, BA, AB, AB, BA order. Each clock starts at HTTP submission. Tokenization, server startup and warm-up are outside the clock. Verifying model hashes can warm the filesystem cache. No prompt reuse or speculative decoding is active.

* **First token** ends at the first streamed token. **First to last** covers the remaining token arrivals. **Complete request** includes the end of the stream. **Server decode** comes from the server’s own timing field.
* For the two-request totals, the [collector](collect.py) sums intervals within each launch before dividing A by B in each pair. It checks the [original timing definitions](../collect.py) against the raw observations and reports both launch orders.
* For **stream pauses**, it measures the gaps between successive tokens within each reply. Across both replies there are 47 + 63 intervals. The p95 is the 105th smallest of 110, and the longest gap is the 110th. These client-side intervals include transport and scheduling time. The pause before a reply and the gap between requests are excluded.

These comparisons test the scheduler on one CPU host. Equal replies establish consistency on this workload. They give no measure of model knowledge or relative GPU speed.

## Verify offline

From the project root on Linux, use Python 3.11 or later. These commands need no GGUF or executable. Add `--complete` to require all six reports.

~~~bash
set -euo pipefail
d=results/desktop/avx512/q4-decode/four/queue
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/test_schedule.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

The [parent](parent.sha256) consists of the [four-row source](../source.sha256) with [two subsequent launcher edits](../../../../grammar-qwen/forecast/stream/command/after.sha256). In a checkout with the [original revision](base.txt), add `--history` to check all 352 source paths. That also applies both the recorded patch and a regenerated patch in separate temporary directories. Both copies must match the [four changed files](after.sha256).

## Run the comparison on another machine

Use the [Linux desktop prerequisites](../../../../../../DESKTOP.md#linux-x86-64), llama.cpp b13171 in `.deps/llama.cpp`, the same two models in `models` and a CPU with AVX-512 VNNI and logical CPUs 0, 2 and 4 available. The example requires Bash. Build paths and binary hashes can differ. Keep the new reports and hashes in a separate directory.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/avx512/q4-decode/four/queue"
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
ninja -C "$s/build/linux" -j3 check-kquants llama-server
python3 -BS "$d/native.py" --source "$s" | cmp - "$d/native.log"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
cp "$d"/{parent,source,before,after}.sha256 "$w/"
python3 -BS "$d/schedule.py" prepare --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
python3 -BS "$d/schedule.py" preflight --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
for tag in q2 q3; do
    args=(--model "$tag" --source "$s" --pins "$w/launch.sha256")
    cmd=(taskset -c 0,2,4 python3 -BuS "$d/schedule.py")
    f="$w/work150-$tag"
    "${cmd[@]}" check "${args[@]}" --out "$f-check.json" >"$f-check.log" 2>&1
    "${cmd[@]}" check "${args[@]}" --avx2 --out "$f-avx2.json" >"$f-avx2.log" 2>&1
    refs=(--proof "$f-check.json" --fallback "$f-avx2.json")
    "${cmd[@]}" time "${args[@]}" "${refs[@]}" --out "$f-time.json" >"$f-time.log" 2>&1
    python3 -BS "$d/schedule.py" audit --pins "$w/launch.sha256" "${refs[@]}" --out "$f-time.json" | cmp - "$f-time.log"
done
~~~
