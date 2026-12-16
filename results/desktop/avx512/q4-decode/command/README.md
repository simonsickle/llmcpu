# Timing a complete Qwen chat command

[Results and replies](summary.md) · [Individual intervals](captures.json) · [Launcher change](release.patch.gz) · [Source and binary hashes](launch.sha256)

With the [measured launcher](patch.py) and the bundled CPU server, try an ordinary question on either `qwen2.5-1.5b` or `qwen3-4b`. Use the packaged Q4_K_M GGUF. Run this example from the repository root.

~~~sh
python3 scripts/local.py qwen2.5-1.5b "Explain a CPU cache in one short paragraph." \
    --threads 3 --ctx 2048 --steps 192 --weights mapped --tuned-ops
~~~

Omit `--tuned-ops` to try the plain command. The preset requests [four-row decoding](../four/README.md) for these models. The client reports on standard error whether it observed this AVX-512 VNNI kernel. Setting `LLMCPU_Q4_GEMV4=0` disables the decoder change. On Qwen3 4B the preset also requests [tuned attention](../../../../../DESKTOP.md#qwen3-4b-attention), so the comparison measures the combined effect.

## What the clock includes

The [driver](decode.py) asks for a two-sentence explanation of a CPU cache and a news update for library visitors in at most 75 words. See [the exact prompts and arguments](captures.json). Each command uses three Linux workers on logical CPUs 0, 2 and 4, one 2,048-position context, the original mapped weights and a limit of 192 output tokens. Generation can stop early. The [results](summary.md) include the model replies and distinguish a natural stop from reaching the limit.

* A uses plain CPU chat. B adds `--tuned-ops`. The diagnostic checks both commands under automatic dispatch and again with AVX2 on the same host. Each setting must reproduce the other’s full vocabulary score digests, output IDs, answer bytes, stopping reason and work counts within its CPU path. Every decision, including an end token, contributes 151,936 FP32 values. These checks measure agreement. The text has no independent quality grade.
* Each timing requires the same model’s two diagnostics. Four pairs per question run in AB, BA, BA, AB order, with the question order reversed on even rounds. Each launch starts a fresh Python client and CPU server. It must return the same text and stop condition as the automatic diagnostic. The timed launches omit full score tracing. Checking model hashes before the experiment can warm the filesystem cache.
* Both intervals begin before starting Python. The first ends when the driver reads the first answer byte from standard output. The second ends after process exit, including shutdown. The paired ratio divides A time by B time in each round and takes the median. Above one favors the preset. The [collector](collect.py) rebuilds the intervals and order splits directly from the recorded launch clocks.

The [earlier kernel comparison](../four/summary.md) used a running server, ignored early stops and fixed the response lengths. This experiment measures a separate use case. It makes no comparison with a GPU.

## Verify offline

On Linux with Python 3.11 or newer, run the commands below. No model or server is required. Add `--complete` to require all six captures. Each replay checks the native sources and server digest against the [previous launch](../../../batching/eight/gaps/command/launch.sha256) and uses the existing [archive writer](../../../batching/prefix-blocks/dense/partial/collect.py). The [check driver](decode.py) also uses the [mapped model protocol](../four/gemv.py).

With `--history`, the collector reads [the parent revision](base.txt) from Git, compares all its [code files](parent.sha256) and verifies the exact previous launch record. It applies the stored patch and a separately regenerated patch to clean copies of the same files. Each must produce [the same two edits](after.sha256).

~~~bash
set -euo pipefail
d=results/desktop/avx512/q4-decode/command
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_decode.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on Linux

Use a CPU with AVX-512 VNNI, the logical CPUs above, the [desktop build prerequisites](../../../../../DESKTOP.md) and the pinned llama.cpp checkout in `.deps/llama.cpp`. Download both models using [fetch_desktop.py](../../../../../scripts/fetch_desktop.py). Keep the new manifest with your measurements. A fresh build can produce a different executable digest.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/avx512/q4-decode/command"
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
    python3 -BS "$d/decode.py" "$mode" --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
done
for model in q2 q3; do
    args=(--model "$model" --source "$s" --pins "$w/launch.sha256")
    cmd=(taskset -c 0,2,4 python3 -BuS "$d/decode.py")
    f="$w/apply153-$model"
    "${cmd[@]}" check "${args[@]}" --out "$f-check.json" >"$f-check.log" 2>&1
    "${cmd[@]}" check "${args[@]}" --avx2 --out "$f-avx2.json" >"$f-avx2.log" 2>&1
    refs=(--proof "$f-check.json" --fallback "$f-avx2.json")
    "${cmd[@]}" time "${args[@]}" "${refs[@]}" --out "$f-time.json" >"$f-time.log" 2>&1
    python3 -BS "$d/decode.py" audit --pins "$w/launch.sha256" "${refs[@]}" --out "$f-time.json" | cmp - "$f-time.log"
done
~~~
