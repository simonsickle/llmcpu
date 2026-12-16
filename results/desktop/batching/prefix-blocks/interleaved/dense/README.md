# Four prompt histories for dense Qwen on Linux

[Results](summary.md) · [Answers and clocks](captures.json) · [Client and server patch](release.patch.gz) · [Build](build.json)

A user switching among documents may need each answer before choosing the next question. With four slots, the CPU server can retain each document's attention cache while answering questions one at a time. The client keeps input order and sends the first question immediately.

Use the client and server from the same [source snapshot](source.sha256). The example takes eight questions from the [driver](office.py). Run it from the repository root with the measured changes installed. Substitute `qwen3-4b` for the larger model or `--slots 1` to keep only the most recent prompt.

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/interleaved/dense
python3 -BS "$d/office.py" questions | \
    python3 -B scripts/batch_prompts.py qwen2.5-1.5b --reuse-prefix --slots 4 \
        --threads 3 --ctx 2048 --weights mapped --steps 16
~~~

Both models use their packaged, memory-mapped Q4_K_M weights. A live producer should flush each JSON line and read the complete reply before sending another. Leave window grouping, partial blocks, tuned operators and `--live` off.

## What stays in memory

Both commands reuse complete blocks of 256 prompt tokens, excluding each prompt's final token and all generated text. The [four-slot policy](../README.md) prefers the longest match. For a shared opening followed by a different branch, it can use an empty slot to keep both documents. A miss fills a free slot or replaces the least recently used history. The client verifies the model alias and block size on every slot before sending requests.

The driver checks the exact server arguments and environment at launch. For four slots the client sets `LLMCPU_PREFIX_DENSE` to the model alias, `LLMCPU_PREFIX_SLOTS=4` and `LLMCPU_KV_PAGES=1`. The server must report `llmcpu_prefix_dense` with that alias, `llmcpu_prefix_slots=4` and `llmcpu_prefix_block=256` on all four slots. Let the client set these controls.

Each history holds up to 2,048 positions. The four histories share the weights. Their separate FP16 keys and values use [on-demand Linux pages](../../../../kv-wide/pages/README.md). The one-slot comparison uses the ordinary allocator. The following capacities exclude weights and other allocations.

| Model | One history | Four histories |
| --- | ---: | ---: |
| Qwen2.5 1.5B | 56 MiB | 224 MiB |
| Qwen3 4B | 288 MiB | 1,152 MiB |

Actual memory use depends on which pages the server touches. The diagnostic samples Linux `VmHWM` after each answer. This high-water mark includes resident model pages and other server allocations.

## Answer checks and timing

The [eight questions](../../window/scores/questions.py) visit three directories in the order A, B, C, A, B, C, A, B. The first two directories share an opening section. A separate seven-question check visits A, B, C, D, A, E, B. Refreshing A makes B the next eviction when E arrives. The final visit to B must recompute its prompt.

For both queues the driver grades the response against the requested field in the [staff directory](../../../../document-alignment/staff.csv). An exact match requires a natural stop and the complete field, including case and whitespace. For example, Clara's team is `Cedar`. A wrong answer can be identical across both commands, so the grade is separate from the following agreement checks.

* Each CPU path runs both commands with greedy generation, natural stops and a 16-token answer limit. The checks compare prompt IDs, generated IDs, stop conditions, output bytes and hashes of all 151,936 FP32 vocabulary scores at each decision.
* The eight-question check also compares each command with the [earlier input-order run](../../dense/window/README.md) for the same model and CPU path. It verifies the answers, prompts, token IDs and score hashes. The single-slot history must reproduce the earlier cache decisions.
* Timing requires passing checks with automatic AVX-512 VNNI dispatch and with AVX2 fallback. Only the eight-question queue is timed. The producer waits for each complete response before submitting the next question.

Four paired rounds run in AB, BA, BA, AB order. A keeps one history and B keeps four. Every command launches a new Python client and CPU server with three workers on Linux logical CPUs 0, 2 and 4. The first, second and eighth reply clocks start before Python launches and end on complete JSON lines. The first-to-last interval covers the seven later requests. The exit clock includes shutdown. Score tracing and memory sampling are disabled during timing. File pages may already be warm after model verification.

A paired time ratio above one favors four histories. The comparison includes the allocator and server settings for each command. It measures a queue with frequent document revisits. A stream of unrelated documents can pay for extra memory without gaining reuse.

## Verify the archive offline

Use Python 3.11 or newer on Linux. The [collector](collect.py) can replay the stored results without weights or a server. Add `--complete` to require all six reports. Add `--history` with the original Git history to verify the 358 [parent inputs](parent.sha256) and replay the stored and [regenerated](patch.py) changes against the [base revision](base.txt).

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/interleaved/dense
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_office.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat with the models

Use Bash, the [Linux desktop prerequisites](../../../../../../DESKTOP.md#linux-x86-64), the pinned b13171 dependency, both packaged models and an idle x86-64 host with AVX-512 VNNI and those CPU IDs. Keep earlier results available in the checkout. The [native probe](native.py) tests model and request eligibility with [synthetic inputs](gates.cpp). The [build verifier](build.py) checks the generated dense branch, compiled context, server and memory allocator using the [four-slot build checks](../build.py). A fresh build can have a different binary digest.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/prefix-blocks/interleaved/dense"
w=$(mktemp -d)
s="$w/src"
mkdir -p "$s/.deps" "$s/models"
git archive "$(cat "$d/base.txt")" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/.deps/llama.cpp" "$s/.deps/llama.cpp"
for model in qwen2.5-1.5b qwen3-4b; do
    ln -s "$PWD/models/$model" "$s/models/$model"
done
(cd "$s" && sha256sum -c --quiet "$d/parent.sha256")
gzip -dc "$d/release.patch.gz" >"$w/release.patch"
git -C "$s" apply --no-index --whitespace=error-all "$w/release.patch"
(cd "$s" && sha256sum -c --quiet "$d/source.sha256" && python3 -BS tests/test_prefix_blocks.py)
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ninja -C "$s/build/linux" -j3 llama-server fit-screen
python3 -BS "$d/native.py" --source "$s" | cmp - "$d/native.log"
cp "$d"/{parent,source,before,after}.sha256 "$w/"
cp "$d/base.txt" "$w/base"
python3 -BS "$d/build.py" --source "$s" --files "$w" >"$w/build.json"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
for action in prepare preflight; do
    python3 -BS "$d/office.py" "$action" --source "$s" --pins "$w/launch.sha256" --server-sha "$server"
done
cmd=(taskset -c 0,2,4 python3 -BuS "$d/office.py")
for tag in q2 q3; do
    f="$w/desk208-$tag"
    args=(--source "$s" --pins "$w/launch.sha256" --model "$tag")
    "${cmd[@]}" check "${args[@]}" --out "$f-check.json" >"$f-check.log" 2>&1
    "${cmd[@]}" check "${args[@]}" --avx2 --out "$f-avx2.json" >"$f-avx2.log" 2>&1
    refs=(--proof "$f-check.json" --fallback "$f-avx2.json")
    "${cmd[@]}" time "${args[@]}" "${refs[@]}" --out "$f-time.json" >"$f-time.log" 2>&1
    for phase in check avx2 time; do
        deps=()
        if [[ $phase == time ]]; then deps=("${refs[@]}"); fi
        python3 -BS "$d/office.py" audit --pins "$w/launch.sha256" --out "$f-$phase.json" \
            "${deps[@]}" | cmp - "$f-$phase.log"
    done
done
~~~
