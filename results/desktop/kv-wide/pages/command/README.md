# Starting short Qwen chats with a large context

[Results](summary.md) · [Launch manifest](launch.sha256) · [Launcher patch](release.patch.gz) · [Statistics and answers](captures.json)

The [Linux allocator](../README.md) reserves the full key and value cache but lets the kernel supply zeroed pages as the model accesses them. A short question often needs only a small part of that cache. This experiment tests a launcher policy that selects the allocator for certain short questions. It leaves the model, maximum context, cache precision, attention settings, weight layout and worker pools in place.

## Commands

With the [measured launcher](patch.py) and bundled CPU server, run from the repository root on Linux x86-64.

~~~bash
question="What is the capital of France? Reply with the city name only."
python3 scripts/local.py qwen3-0.6b "$question" --threads 3 --ctx 8192 --steps 48
python3 scripts/local.py qwen2.5-1.5b "$question" --threads 3 --ctx 8192 --steps 48 --tuned-ops
python3 scripts/local.py qwen3-4b "$question" --threads 3 --ctx 8192 --steps 48 --tuned-ops
~~~

The control (A) sets `LLMCPU_KV_PAGES=0` and requests `--tuned-ops` explicitly for each model. The candidate (B) runs the commands above. Qwen3 0.6B can select its operators automatically. Supplying an environment override skips that selection, so keep `--tuned-ops` in A for this model too. Compare the first command with the following control.

~~~bash
LLMCPU_KV_PAGES=0 python3 scripts/local.py qwen3-0.6b "$question" \
    --threads 3 --ctx 8192 --steps 48 --tuned-ops
~~~

The policy accepts a one-shot question of 1–128 UTF-8 bytes, a limit of at most 512 output tokens and 4,096 or 8,192 positions. The bundled Qwen3 0.6B Q8_0 download uses three or four workers with the `repack` loading policy, including `auto` without a prepared pack. Qwen2.5 1.5B and Qwen3 4B use three workers, `--tuned-ops` and mapped Q4_K_M weights. Prompt and generation worker counts must agree. The commands omit context files, custom masks and other overrides. Environment variables starting with `LLMCPU_`, `GGML_` or `LLAMA_` skip this automatic allocation policy. Explicit controls still apply.

## What the measurements cover

The [driver](quick.py) asks for the capital of France at both context sizes with a 48-token limit. It also asks for an explanation of CPU caching at 4,096 positions with a 192-token limit. A length stop means the model reached that limit. The comparison uses the same [server](../launch.sha256) as the allocator study. Only [the launcher and its tests](after.sha256) changed in this experiment.

* The first diagnostic checks the actual server, CPU affinity, weight layout, operator settings, KV mapping size and page resets. The second forces AVX2 after the launcher makes its selection. Within each CPU path A and B must match on prompt and generation counts, stop reason, text, every output ID and the digest of each full 151,936-value FP32 score vector. The answers in the archive show agreement, with no independent quality grade.
* Each diagnostic samples the server’s `VmHWM` through the end of each answer. This sample includes model pages and other allocations. The KV column gives the size of the full virtual cache. A longer conversation can eventually use all of it. The [earlier article comparison](../summary.md) shows how loading costs can shift into prompt processing.
* Timings require both diagnostics for the same model and worker count. Each launch starts a new Python interpreter and server without score tracing. Hashing the model before the run can warm its file pages. The city question has eight pairs at each context size. The cache question has four. Launch order repeats AB, BA, BA, AB and the case order reverses on even rounds.
* The first-byte clock ends when the reader receives the first byte of the answer on standard output. Exit includes shutdown. Linux `getrusage` supplies CPU time and minor page faults across child processes. The launcher reports setup time through readiness, rounded to 10 ms. The [raw statistics](captures.json) include these intervals, individual ratios and order splits. The clocks measure one Linux machine with recently read weights.

## Verify offline

Use Linux with Python 3.11 or newer. The [collector](collect.py) rechecks the server against its original launch manifest, recounts score rows and page resets, recalculates paired metrics and validates the transcript of every capture. It uses the [shared archive writer](../../../batching/prefix-blocks/dense/partial/collect.py). Add `--complete` to require all 12 captures. With `--history` and the original repository history, it also verifies all 358 [parent files](parent.sha256) at [the base revision](base.txt) and compares both the saved and regenerated patches with [the measured tree](source.sha256).

~~~bash
set -euo pipefail
d=results/desktop/kv-wide/pages/command
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_quick.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on Linux

Use a Linux x86-64 CPU with AVX-512 VNNI, the logical CPU IDs below, the [desktop prerequisites](../../../../../DESKTOP.md#linux-x86-64) and the pinned llama.cpp checkout. Download the three model aliases above with [fetch_desktop.py](../../../../../scripts/fetch_desktop.py). Build in a fresh directory and keep the new measurements there. A locally built executable can have a different hash.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/kv-wide/pages/command"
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
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF
ninja -C "$s/build/linux" -j3 llama-server
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
cp "$d"/{parent,source,before,after}.sha256 "$w/"
for mode in prepare preflight; do
    python3 -BS "$d/quick.py" "$mode" --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
done
for tag in small four q2 q3; do
    cpus=0,2,4
    if [[ $tag == four ]]; then cpus=0,1,2,4; fi
    args=(--model "$tag" --source "$s" --pins "$w/launch.sha256")
    cmd=(taskset -c "$cpus" python3 -BuS "$d/quick.py")
    f="$w/quick174-$tag"
    "${cmd[@]}" check "${args[@]}" --out "$f-check.json" >"$f-check.log" 2>&1
    "${cmd[@]}" check "${args[@]}" --avx2 --out "$f-avx2.json" >"$f-avx2.log" 2>&1
    refs=(--proof "$f-check.json" --fallback "$f-avx2.json")
    "${cmd[@]}" time "${args[@]}" "${refs[@]}" --out "$f-time.json" >"$f-time.log" 2>&1
    for phase in check avx2 time; do
        deps=()
        if [[ $phase == time ]]; then deps=("${refs[@]}"); fi
        python3 -BS "$d/quick.py" audit --pins "$w/launch.sha256" --out "$f-$phase.json" \
            "${deps[@]}" | cmp - "$f-$phase.log"
    done
done
~~~
