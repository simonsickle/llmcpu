# Longer shared documents on Qwen2.5 1.5B and Qwen3 4B

[Measurements](summary.md) · [Capture identities](captures.json) · [Source and binary hashes](launch.sha256) · [Launcher and server patch](release.patch.gz)

The [JSON Lines client](../../../../../../scripts/batch_prompts.py) can reuse complete 256-token blocks from the preceding prompt in one mapped 4,096-token slot. This experiment uses three workers for both prompt processing and generation. With the patched launcher, supply a JSON Lines file with a shared document at the start of each question. For example, on Linux, try either command after [building and downloading the model](../../../../../../DESKTOP.md#linux-x86-64).

~~~bash
python3 scripts/batch_prompts.py qwen2.5-1.5b questions.jsonl --reuse-prefix --ctx 4096 --threads 3
python3 scripts/batch_prompts.py qwen3-4b questions.jsonl --reuse-prefix --ctx 4096 --threads 3 --tuned-ops
~~~

These modes keep input order. Omit `--partial-prefix` and `--prefix-window`. The [earlier partial-block study](../partial/README.md) used 2,048 positions.

## What is measured

The [controller](longdense.py) generates three raw questions about a fictional directory with six branches. Each question includes the full directory. The two follow-ups must each reuse at least 2,048 input tokens on a cache hit. The first question has an empty cache. Each completion uses four greedy tokens with EOS ignored. These runs measure identical work on fixed outputs and do not grade answer quality or natural stopping.

* The score checks compare fresh requests, `--recompute-prefix` and `--reuse-prefix`. On Qwen3 4B, they also check `--reuse-prefix --tuned-ops`. Each setting must match the reference prompt IDs, generated IDs, text, stop reasons and full vocabulary digests. The controller checks each cache credit against the shared prompt prefix. Twelve decisions with 151,936 FP32 scores each give 1,823,232 checked values per setting.
* Automatic dispatch and AVX2 run on the same CPU host. The latter disables AVX-512 and VNNI. With automatic dispatch, the tuned Qwen3 run must actually use the three prompt optimizations and the paired attention path for four queries per key head, with prefetch.
* Timings require both score checks for the model. A recomputes every prompt with ordinary attention. B uses prefix reuse on both models and also enables tuned attention on Qwen3 4B. The Qwen3 result measures the **combined** change. For the separate contribution of attention under reuse, see the [2,048-position comparison](../../tuned/summary.md).
* Both servers run once to warm up. Four measured pairs then run in AB, BA, BA, AB order without score tracing. Each queue clock starts after server setup and includes its first uncached question. The follow-up interval sums the two waits for the first token. The prompt processing interval sums the three server-reported prompt times. File pages may persist across launches.

## Check offline

Use Python 3.11 or newer from the repository root. The [collector](collect.py) reuses the [earlier archive checks](../partial/collect.py). It verifies the [two-object link record](link.json), compares original console output and recomputes the tables, statistics and checksums. Add `--complete` to require all six reports. Add `--history` to replay both the [generator](patch.py) and the archived patch against the five [original files](before.sha256) in a checkout containing the base revision listed in `captures.json`. Both paths must produce the [same five files](after.sha256).

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/dense/long
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_longdense.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on Linux

Start in the repository root with the two original Q4_K_M files in `models`. The following commands use an AVX-512 VNNI host with logical CPUs 0, 2 and 4 available. The [fixture generator](fixture.py) adds 4,096-position cases to the [earlier native fixture](../combined/fixture.cpp). The [link verifier](link.py) records a controlled rebuild on the original machine. A fresh server build may have a different digest, so retain its new manifest alongside its measurements.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/prefix-blocks/dense/long"
w=$(mktemp -d)
s="$w/src"
mkdir "$s"
base=$(python3 -BS -c 'import json,sys; print(json.load(open(sys.argv[1]))["base"])' "$d/captures.json")
git archive "$base" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/models" "$s/models"
gzip -dc "$d/release.patch.gz" | git -C "$s" apply --no-index --whitespace=error-all -
(cd "$s" && sha256sum -c "$d/after.sha256")
python3 -BS "$d/fixture.py" "$d/../combined/fixture.cpp" "$w/fixture.cpp"
c++ -std=c++17 -O2 -Wall -Wextra -Werror -I"$s/src/desktop" -I"$d/../fixture" \
    "$w/fixture.cpp" -o "$w/fixture"
"$w/fixture" | cmp - "$d/fixture.log"
(cd "$s" && bash scripts/build_desktop.sh)
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
python3 -BS "$d/longdense.py" prepare --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
for tag in q2 q3; do
    model=qwen3-4b
    if [[ $tag == q2 ]]; then model=qwen2.5-1.5b; fi
    args=(--model "$model" --source "$s" --pins "$w/launch.sha256")
    f="$w/long120-$tag"
    cmd=(taskset -c 0,2,4 python3 -BuS "$d/longdense.py")
    "${cmd[@]}" check "${args[@]}" --out "$f-check.json" >"$f-check.log" 2>&1
    "${cmd[@]}" check "${args[@]}" --avx2 --out "$f-avx2.json" >"$f-avx2.log" 2>&1
    refs=(--proof "$f-check.json" --fallback "$f-avx2.json")
    "${cmd[@]}" time "${args[@]}" "${refs[@]}" --out "$f-time.json" >"$f-time.log" 2>&1
    python3 -BS "$d/longdense.py" audit --pins "$w/launch.sha256" "${refs[@]}" --out "$f-time.json" | cmp - "$f-time.log"
done
~~~
