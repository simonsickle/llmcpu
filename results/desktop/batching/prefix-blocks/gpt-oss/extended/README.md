# Reusing GPT-OSS prompts after longer answers

[Results](summary.md) · [Collector](collect.py) · [Build receipt](build.json) · [Source change](release.patch.gz)

A shared document can still trigger full prompt evaluation when the previous answer pushes older positions out of the sliding attention cache. This experiment keeps GPT-OSS 20B’s 512-cell ring and tests a longer rewind at one particular alignment. The earlier [ring comparison](../ring/summary.md) found that rewinding 257 positions at a 768-token boundary changed the vocabulary scores even though the generated IDs agreed. That boundary keeps the original 256-position limit.

On the measured source, use a mapped 11.28 GiB GPT-OSS 20B MXFP4 GGUF with one 2,048-position slot and three Linux CPU workers. From the repository root, run the following commands to try the same four questions.

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/gpt-oss/extended
python3 -BS "$d/rewind.py" questions | \
    python3 scripts/batch_prompts.py gpt-oss-20b --threads 3 --steps 96 --reuse-prefix --extend-rewind
~~~

Omit `--extend-rewind` to compare with ordinary reuse. The experiment uses ordinary chat, the default final-answer parser and no draft or extra expert reader. The [selected expert read study](../layer-queue/README.md) addresses launch latency separately.

## Why alignment matters

A stores the preceding prompt and reuses complete 256-token blocks when at most 256 committed positions follow the boundary. B adds `--extend-rewind`. When the retained length is a multiple of 512, removing the suffix frees column zero for the next write. The 128 most recent retained positions are enough for the attention window. B therefore allows up to 384 committed positions after that boundary, including no more than 256 from the prior prompt. The server checks the physical order, sequence ownership and length of both KV stores. A failed check falls back to fresh evaluation.

The [driver](rewind.py) starts with an 85-token arithmetic question. Then it asks three arithmetic questions after the same fictional staff directory, each with a 767-token prompt. The template includes a calendar date. Both settings keep at least the last token of each prompt outside the cache hit. The greatest eligible shared boundary for the directory questions is 512. If the prior answer had `N` generated IDs, the number of positions to undo is `767 + N − 1 − 512` because the last sampled ID never entered the cache. Two successful extended rewinds avoid 1,024 prompt evaluations in total. These questions test the cache and simple arithmetic. They do not measure comprehension of the directory.

## Checks and timing

The [native fixture](native.py) exercises the [rewind rules](extended.inc) without a model. It checks 14,336 boundary and length combinations, including 384 additional legal rewinds at retained lengths of 512, 1,024 and 1,536. Another 48 synthetic queue transitions check physical writes and visible attention positions. The [build checker](build.py) uses the generated server and context files, compiler commands, Ninja dependencies and Release objects to identify the tested binary. The [collector](collect.py) independently recomputes cache hits, rewind distances and timing intervals.

The automatic diagnostic requires AVX-512 VNNI MXFP4 and Q8_0 dispatch. The fallback diagnostic disables AVX-512 and VNNI. Each diagnostic compares A and B on the rendered inputs, generated IDs, final answers, stopping reasons and full vocabulary score digests. Each sampled decision contributes 201,088 FP32 scores. Acceptance requires agreement within each CPU path. The report also counts matching histories and score sequences across CPU paths. Greedy decoding allows natural stops and caps answers at 96 generated IDs. The archive stores hashes of generated histories and the final answers.

Timing requires both checks and both extended hits. Four pairs launch in AB, BA, BA, AB order. Each queue starts a new server. The clocks begin just before entering the batch command in Python, after loading the driver and checking the model file. Each reply clock ends at a complete JSON line. The whole command includes shutdown. Full score tracing is disabled for timing. The controller records initial model residency and leaves file pages in the OS cache. Earlier launches and model hashing can warm the GGUF.

## Verify without a model

Use Python 3.11 or later. `--complete` requires both checks and all timings. With the original Git history, adding `--history` compares the [base](base.txt) with [358 source hashes](parent.sha256) and replays both the saved patch and the [patch generator](patch.py). The [archive writer](../../dense/partial/collect.py) keeps each report and console transcript unchanged inside its gzip file.

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/gpt-oss/extended
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_rewind.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on Linux

Use the [Linux build requirements](../../../../../../DESKTOP.md#linux-x86-64), llama.cpp b13171 in `.deps/llama.cpp` and the model in `models`. The measured launches use `--mask 0x15` for logical CPUs 0, 2 and 4 on an AMD EPYC 9V74 guest with 4 KiB system pages. Keep all runs on the same UTC date. Start well ahead of midnight. A different toolchain or build path can change the executable digest, so record a fresh manifest for new measurements.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/prefix-blocks/gpt-oss/extended"
w=$(mktemp -d)
s="$w/src"
mkdir -p "$s"
git archive "$(cat "$d/base.txt")" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
for item in .deps results models; do ln -s "$PWD/$item" "$s/$item"; done
(cd "$s" && sha256sum -c --quiet "$d/parent.sha256")
gzip -dc "$d/release.patch.gz" | git -C "$s" apply --no-index --whitespace=error-all -
(cd "$s" && sha256sum -c --quiet "$d/source.sha256")
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ninja -C "$s/build/linux" -j3 llama-server
python3 -BS "$d/native.py" --source "$s" | cmp - "$d/native.log"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
cp "$d"/{parent,source,after}.sha256 "$w/"
args=(--source "$s" --pins "$w/launch.sha256")
python3 -BS "$d/rewind.py" prepare "${args[@]}" --server-sha "$server"
python3 -BS "$d/rewind.py" preflight "${args[@]}" --server-sha "$server"
cmd=(taskset -c 0,2,4 python3 -BuS "$d/rewind.py")
f="$w/ring195"
"${cmd[@]}" check "${args[@]}" --out "$f-check.json" >"$f-check.log" 2>&1
"${cmd[@]}" check --avx2 "${args[@]}" --out "$f-avx2.json" >"$f-avx2.log" 2>&1
python3 -BS "$d/rewind.py" gate --pins "$w/launch.sha256" --out "$f-check.json" --fallback "$f-avx2.json" | grep -x OPEN
refs=(--proof "$f-check.json" --fallback "$f-avx2.json")
"${cmd[@]}" time "${args[@]}" "${refs[@]}" --out "$f-time.json" >"$f-time.log" 2>&1
for phase in check avx2; do
    python3 -BS "$d/rewind.py" audit --pins "$w/launch.sha256" --out "$f-$phase.json" | cmp - "$f-$phase.log"
done
python3 -BS "$d/rewind.py" audit --pins "$w/launch.sha256" "${refs[@]}" --out "$f-time.json" | cmp - "$f-time.log"
~~~
