# One question at a time across several documents

[Results](summary.md) · [Answers and measurements](captures.json) · [Build](build.json) · [Launcher and server change](release.patch.gz)

A caller may need the current answer before choosing the next question. For example, a directory lookup might alternate among several offices. Keeping four independent prompt histories lets the next question return to an earlier document immediately. The client sends one request at a time, in input order, without waiting for a group to fill.

Use the [measured client](patch.py), the matching Linux CPU server and either `qwen3-0.6b` Q8_0 or `granite-moe` Q4_K_M. From the repository root, try this example.

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/interleaved
python3 -BS "$d/holds.py" questions | \
    python3 scripts/batch_prompts.py qwen3-0.6b --reuse-prefix --slots 4 \
        --threads 3 --ctx 2048 --weights mapped --steps 16
~~~

Use `--slots 1` for the comparison. When writing to the pipe interactively, flush each complete line. Omit window grouping, partial blocks, tuned operators and `--live`. The server must advertise complete blocks of 256 tokens on every slot and four separate histories when requested. Both models use the same mapped weights for either slot count.

## Choosing a slot

The [client](../../../../../scripts/batch_prompts.py) compares prompt token IDs using [complete blocks](../release/README.md). A block containing either prompt's final token is ineligible. Text generated in an earlier answer earns no cache credit.

* Choose the largest reusable prefix. A tie on a nonzero match favors the most recently used slot.
* If only part of the document matches and a slot has no reusable blocks, prefer that free slot. This preserves separate branches that begin with the same section.
* On a miss, prefer a free slot and then evict the least recently used history. Free slots break ties by age and then by slot number.

Each slot has its own 2,048-position key and value cache. The combined allocation reserves 8,192 positions. Four slots request [on-demand Linux pages](../../../kv-wide/pages/README.md). The one-slot baseline keeps the ordinary allocator. The comparison measures the two complete commands, including their different storage and server settings. Keeping several documents can increase memory use. Allow for the entire cache if all slots fill.

## What was measured

The [driver](holds.py) uses the [eight interleaved questions](../window/scores/questions.py) with the model's chat template. The documents appear in the order A, B, C, A, B, C, A, B. A and B share an opening section. A separate seven-question check uses branches A, B, C, D, A, E, B. Returning to A protects it when E replaces B. The last question must recompute B even though its prompt resembles the second question.

Each model uses three workers on Linux CPUs 0, 2 and 4. Generation is greedy, with a 16-token limit and natural stops. The checks run with AVX-512 VNNI available and again with the AVX2 fallback. Within each CPU setting, the two commands must match the prompt IDs, generated IDs, stop conditions, response bytes and hashes of every pre-sampling FP32 vocabulary row. Preserving the same answer says nothing about its factual accuracy. The diagnostic also records the server's Linux `VmHWM` after each answer. The table shows the largest sampled value for each process, including model pages and other allocations. These individual samples may vary between hosts.

The eight-question timing requires both checks for that model. Four paired rounds run in AB, BA, BA, AB order. A keeps one history and B keeps four. Each timed command starts a new Python client and server. The producer sends one JSON line, waits for its complete answer, then sends the next. The time to the first reply includes startup. The time through process exit includes shutdown. The interval from the first answer to the last covers the seven later requests. Score tracing and memory sampling stay outside these measurements. Checking the GGUF digest can warm file pages before launch. The measured prompts repeatedly revisit three documents. Unrelated questions may see little reuse.

## Verify offline

On Linux with Python 3.11 or newer, these commands replay the published reports without starting a server. The [collector](collect.py) checks slot choices, cache credit, full score counts and interleaved send and reply clocks. It uses the [shared archive writer](../dense/partial/collect.py). Add `--complete` to require both checks and the timings for each model. With the original history, `--history` verifies all 358 [input files](parent.sha256) against the [base revision](base.txt) and recreates the [changed files](after.sha256) using both the recorded and regenerated patches.

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/interleaved
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_holds.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on Linux

Use the [desktop prerequisites](../../../../../DESKTOP.md#linux-x86-64), the pinned b13171 checkout, the two packaged models and an otherwise idle Linux x86-64 host with AVX-512 VNNI and the CPU IDs above. Keep the earlier results in the checkout for the driver and build checks. Use a fresh export and manifest because the executable hash can vary with build path or toolchain. The [native probe](native.py) checks the context and request gates with [synthetic metadata](gates.cpp). The [build verifier](build.py) checks the server and context objects and reuses the [KV allocation verifier](../../../kv-wide/pages/build.py).

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/prefix-blocks/interleaved"
w=$(mktemp -d)
s="$w/src"
mkdir -p "$s/.deps" "$s/models"
git archive "$(cat "$d/base.txt")" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/.deps/llama.cpp" "$s/.deps/llama.cpp"
for model in qwen3-0.6b granite-moe; do
    ln -s "$PWD/models/$model" "$s/models/$model"
done
(cd "$s" && sha256sum -c --quiet "$d/parent.sha256")
gzip -dc "$d/release.patch.gz" >"$w/release.patch"
git -C "$s" apply --no-index --whitespace=error-all "$w/release.patch"
(cd "$s" && sha256sum -c --quiet "$d/source.sha256")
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
    python3 -BS "$d/holds.py" "$action" --source "$s" --pins "$w/launch.sha256" --server-sha "$server"
done
cmd=(taskset -c 0,2,4 python3 -BuS "$d/holds.py")
for tag in granite q3; do
    f="$w/holds175-$tag"
    args=(--source "$s" --pins "$w/launch.sha256" --model "$tag")
    "${cmd[@]}" check "${args[@]}" --out "$f-check.json" >"$f-check.log" 2>&1
    "${cmd[@]}" check "${args[@]}" --avx2 --out "$f-avx2.json" >"$f-avx2.log" 2>&1
    refs=(--proof "$f-check.json" --fallback "$f-avx2.json")
    "${cmd[@]}" time "${args[@]}" "${refs[@]}" --out "$f-time.json" >"$f-time.log" 2>&1
    for phase in check avx2 time; do
        deps=()
        if [[ $phase == time ]]; then deps=("${refs[@]}"); fi
        python3 -BS "$d/holds.py" audit --pins "$w/launch.sha256" --out "$f-$phase.json" \
            "${deps[@]}" | cmp - "$f-$phase.log"
    done
done
~~~
