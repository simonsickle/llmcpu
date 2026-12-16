# Automatic attention in Qwen3 0.6B chat

[Results](summary.md) · [Short-question follow-up](short/README.md) · [Original records](captures.json) · [Two-file change](release.patch.gz) · [Launch manifest](launch.sha256)

This comparison asks how quickly a reader sees an answer when the Linux [launcher](../../../../../scripts/local.py) can request the AVX-512 attention kernels automatically. It uses the bundled Qwen3 0.6B Q8_0 GGUF with a 4,096-token context, up to 48 generated tokens, three or four workers and the default weight setting without a prepared pack. Both use the same `repack` loading policy. This permits repacking where the CPU supports it. On this x86 build the Q8_0 weights keep their original layout. The [server](../../../batching/eight/gaps/command/launch.sha256) stays fixed. The patch changes the launcher and its tests only.

The plain control adds `--plain-ops` to the same chat command. The automatic command can request the operators used by `--tuned-ops`. Each kernel still checks the CPU and input shape. To keep explicit controls intact, automatic selection skips environments with `LLMCPU_`, `GGML_` or `LLAMA_` settings.

## What the checks cover

The [driver](chat.py) compares a question about the capital of France, a question about percentages in an [article](../../../experts.md) and a two-turn conversation using the article. For the one-shot article it also runs `--tuned-ops` explicitly. Each diagnostic runs the Python launcher and adds server tracing after operator selection. A second check restricts the server to AVX2 at the same boundary. Within each CPU setting, the driver checks the output and stop condition, prompt and cache counts, generated IDs and hashes of every full vocabulary vector. Each sampled ID, including EOS, accounts for 151,936 FP32 values. Matching a reference answer does not establish factual accuracy.

The short prompt stays below the 64-query threshold for tiled attention. This checks the cost of automatic selection when the extra kernels stay off. The article supplies more than 2,048 prompt tokens. On the follow-up question the server must reuse at least 2,048 cached tokens. The table sums evaluated and cached prompt positions separately across both turns. [Per-turn answers](captures.json) include the original text and stop reasons.

Timings require both diagnostics for the same worker count. Each measured command starts a new Python process and a new server without score tracing. Four pairs run in AB, BA, BA, AB order for each one-shot prompt. A uses the plain control and B allows automatic selection. The clock starts at launch and records the first stdout byte and completion. Both timings include startup. File pages can remain cached between launches. These small samples describe one Linux machine and one model.

## Verify offline

The launcher starts with the [352 historical source paths](../../../batching/prefix-blocks/dense/partial/launch.sha256) and checks `scripts/table_prompts.py` and `tests/test_table_prompts.py` against their [published hashes](../../../batching/prefix-blocks/dense/long/focus/after.sha256). This archive also requires all three gap scheduler files from the prior launch, for 357 paths. It checks every path, excluding the server and driver from these counts.

Run from the repository root with Python 3.11 or newer on Linux. No model is required. Add `--complete` to require all six reports. The [collector](collect.py) uses the [existing archive writer](../../../batching/prefix-blocks/dense/partial/collect.py). With `--history` it also reads all 357 [parent files](parent.sha256) from [the recorded commit](base.txt) and checks that the archived patch and the [independently generated patch](patch.py) both produce [the same files](after.sha256).

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/automatic
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/test_chat.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on Linux

Use a machine with AVX-512 VNNI, the logical CPU IDs below and the [desktop build prerequisites](../../../../../DESKTOP.md). Download `qwen3-0.6b` with [fetch_desktop.py](../../../../../scripts/fetch_desktop.py) and use the project's pinned llama.cpp checkout. The export links the model directory and leaves the prepared weight cache outside the trial. Keep the new reports and launch manifest together. A fresh build can have a different hash.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/avx512/prompt-attention/automatic"
w=$(mktemp -d)
s="$w/src"
mkdir -p "$s/.deps" "$s/models"
git archive "$(cat "$d/base.txt")" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/.deps/llama.cpp" "$s/.deps/llama.cpp"
ln -s "$PWD/models/qwen3-0.6b" "$s/models/qwen3-0.6b"
(cd "$s" && sha256sum -c --quiet "$d/parent.sha256")
gzip -dc "$d/release.patch.gz" | git -C "$s" apply --no-index --whitespace=error-all -
(cd "$s" && sha256sum -c --quiet "$d/source.sha256")
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF
ninja -C "$s/build/linux" -j3 llama-server
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
cp "$d"/{parent,source,before,after}.sha256 "$w/"
for mode in prepare preflight; do
    python3 -BS "$d/chat.py" "$mode" --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
done
for n in 3 4; do
    cpus=0,2,4
    if [[ $n == 4 ]];then cpus=0,1,2,4;fi
    args=(--threads "$n" --source "$s" --pins "$w/launch.sha256")
    cmd=(taskset -c "$cpus" python3 -BuS "$d/chat.py")
    f="$w/chat133-$n"
    "${cmd[@]}" check "${args[@]}" --out "$f-check.json" >"$f-check.log" 2>&1
    "${cmd[@]}" check "${args[@]}" --avx2 --out "$f-avx2.json" >"$f-avx2.log" 2>&1
    refs=(--proof "$f-check.json" --fallback "$f-avx2.json")
    "${cmd[@]}" time "${args[@]}" "${refs[@]}" --out "$f-time.json" >"$f-time.log" 2>&1
    python3 -BS "$d/chat.py" audit --pins "$w/launch.sha256" "${refs[@]}" --out "$f-time.json" | cmp - "$f-time.log"
done
~~~
