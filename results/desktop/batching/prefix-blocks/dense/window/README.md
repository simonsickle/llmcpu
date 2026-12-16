# Ask about interleaved documents on dense Qwen models

[Results](summary.md) · [Answers, orders and intervals](captures.json) · [Client change](release.patch.gz) · [Source and binary hashes](launch.sha256)

A queue alternates between three fictional staff directories. Grouping questions about the same directory lets the model reuse more of the preceding prompt. The [JSON Lines client](../../../../../../scripts/batch_prompts.py) returns answers in input order, even when it executes the questions in a different order. Early answers can be delayed.

With the measured client, the CPU server and the mapped Q4_K_M weights, run this example from the project root. Substitute `qwen3-4b` to use the larger model. Both models use one slot.

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/dense/window
python3 -BS "$d/window.py" questions | \
    python3 scripts/batch_prompts.py qwen2.5-1.5b --threads 3 --ctx 2048 --steps 16 \
        --weights mapped --reuse-prefix --prefix-window 8
~~~

Omit `--prefix-window 8` for the comparison in input order. To try the four-row final group, use `questions --tail` and `--ctx 4096`. The client accepts windows from 4 through 64 with `--reuse-prefix`. Leave `--partial-prefix` and `--tuned-ops` off. Use input order when the sender needs each reply before it can submit the next line.

## What is checked

The [driver](window.py) takes the [eight interleaved questions](../../window/scores/questions.py) and removes the raw answer cue before applying the chat template. It also checks four of those questions in a 4,096-position slot. Each has a 16-token answer limit with natural stops enabled. The test covers three Linux workers on logical CPUs 0, 2 and 4.

* A uses ordinary prefix reuse. B adds an eight-question window. In both modes the first question is sent immediately. A complete window also preserves its last question so that later windows can use its prefix. At end of input a shorter final group can move its last question.
* The [collector](collect.py) independently compares the input token IDs of each pair of consecutive requests in execution order. It counts matching complete groups of 256, excluding the last token of each prompt and all answer tokens. The driver enumerates every legal order. The collector uses dynamic programming to find the best continuation from each row and remaining set of questions. Both checks require the measured window to achieve the maximum reuse on these two queues. Reordering keeps each question's full input.
* Each diagnostic uses the ordinary client parser and HTTP transport with score and ID tracing. The checks compare the two schedules within each CPU path, using automatic AVX-512 VNNI dispatch and a separate AVX2 run on the same host. Every corresponding answer must match on token IDs, stopping reason, output bytes and full vocabulary score digests. A single decision has 151,936 FP32 scores. This checks agreement. Answer quality was not graded.

## What is timed

Both diagnostics must pass before timing the eight questions in the 2,048-position slot. The separate four-question check has no timings. The measured commands run in AB, BA, BA, AB order without score tracing. Each starts a new client and server and must reproduce the ordered answers from the automatic diagnostic. File pages can remain cached after model verification or earlier runs.

The driver supplies the questions on standard input and starts the clock before launching Python. Answer times end on receipt of complete JSON lines. Several replies can arrive together. Exit includes shutdown. The collector recomputes elapsed times from the recorded clocks, takes ratios within each pair and reports both launch orders. A ratio above one favors B.

## Verify offline

Use Python 3.11 or newer on Linux from the repository root. The [archive writer](../partial/collect.py) checks every stored file and the original reports. Add `--complete` to require all six reports.

The collector binds all 357 [parent source files](parent.sha256) and the executable to the [eight-slot server build](../../../eight/gaps/command/launch.sha256). Only the batch client and its tests change. Add `--history` in the original Git history to verify the [parent revision](base.txt) and apply both the stored patch and a [regenerated patch](patch.py) independently. Both must yield the [same two changed files](after.sha256).

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/dense/window
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_window.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on Linux

Use a CPU with AVX-512 VNNI, the logical CPUs above, the [desktop build prerequisites](../../../../../../DESKTOP.md) and the pinned llama.cpp checkout in `.deps/llama.cpp`. Download both models using [fetch_desktop.py](../../../../../../scripts/fetch_desktop.py). Keep the new manifest with your measurements. A fresh build can produce a different executable digest.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/prefix-blocks/dense/window"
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
    python3 -BS "$d/window.py" "$mode" --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
done
for model in q2 q3; do
    args=(--model "$model" --source "$s" --pins "$w/launch.sha256")
    cmd=(taskset -c 0,2,4 python3 -BuS "$d/window.py")
    f="$w/group156-$model"
    "${cmd[@]}" check "${args[@]}" --out "$f-check.json" >"$f-check.log" 2>&1
    "${cmd[@]}" check "${args[@]}" --avx2 --out "$f-avx2.json" >"$f-avx2.log" 2>&1
    refs=(--proof "$f-check.json" --fallback "$f-avx2.json")
    "${cmd[@]}" time "${args[@]}" "${refs[@]}" --out "$f-time.json" >"$f-time.log" 2>&1
    python3 -BS "$d/window.py" audit --pins "$w/launch.sha256" "${refs[@]}" --out "$f-time.json" | cmp - "$f-time.log"
done
~~~
