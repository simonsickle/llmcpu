# Reusing the end of a shared document on Qwen3 4B and Qwen2.5 1.5B

[Results](summary.md) · [Raw capture hashes and statistics](captures.json) · [Launch manifest](launch.sha256) · [Build record](link.json)

Three questions ask for a city, desk and team in the same [staff directory](../../../../document-alignment/staff.csv). On the [earlier complete-block test](../combined/serve/summary.md), the last two questions each reused 512 prompt tokens. Parts of the next 256-token block still matched.

A uses `--reuse-prefix` alone. B adds `--partial-prefix`. Both configurations map one Q4_K_M file, process requests in input order and keep one 2,048-token slot on three Linux CPU workers. Each arm starts from an empty prompt cache. These runs use the same executable for both settings. They leave `--tuned-ops` and `--prefix-window` off.

## How much of the final block can the server keep?

The server first credits the complete 256-token blocks shared by the preceding and current prompts. The final token of each prompt and all answer tokens are excluded. For an additional hit, both prompts must end in the next block. B keeps as many more shared groups of 32 as possible while leaving at least 64 prompt tokens in that block on **both** sides. This preserves a full query tile and keeps later microbatch boundaries fixed. A short tail or a question crossing into a later block receives only the ordinary full-block credit.

The [controller](partial.py) checks the server’s advertised 32-token step and independently recomputes the expected credit. It requires both follow-up questions to use the extra credit. The [C++ test](limit.cpp) checks the boundary rule against an enumerating reference. The [native transcript](limit.log) gives counts of test cases and partial hits.

## What the comparisons measure

Both settings use the JSON Lines argument parser, tokenization, queue and [fixed-length streaming transport](../../long/requests/README.md). The transport asks for four greedy tokens per question and ignores EOS. These comparisons test output identity for fixed work. Natural stopping and the factual quality of the answers are outside this test.

* Automatic and AVX2 checks each compare prompt IDs, generated IDs, text and digests of all 151,936 FP32 vocabulary scores at each sampled position with their corresponding [fresh, recompute and complete-block reference](../combined/serve/README.md). AVX2 disables AVX-512 and VNNI on the same host.
* Each timing requires both checks for that model. It disables score tracing. One unmeasured AB pair precedes four timed pairs in AB, BA, BA, AB order. CPU IDs are 0, 2 and 4. The server is ready when the queue clock starts. The first request has no prefix hit. The follow-up interval adds the two waits for the first token. The server prompt interval adds prompt processing time across all three requests. File pages can stay resident between launches.

## Verify offline

From the repository root use Python 3.11 or later. No GGUF or native executable is needed. The [collector](collect.py) replays the checks and transcript of every archived run, verifies the [link record](link.py) and regenerates the statistics and tables in memory. Add `--complete` to require all six reports. Add `--history` in a checkout with the original SHA-256 Git history to check both the [recorded patch](release.patch.gz) and the [generator](patch.py) against the [original](before.sha256) and [changed](after.sha256) files. The base commit appears as `base` in [captures.json](captures.json).

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/dense/partial
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_partial.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
~~~

The recorded Linux link reproduces the [prior combined executable](../../../../qwen-commands/launch.sha256) before replacing two archive members. The launcher checks seven changed files against the 352 source files from the prior build. A new build can have a different server digest. Retain its launch manifest with its measurements.

## Reproduce on Linux

Use an AVX-512 VNNI machine with the three CPU IDs available. Start from the project root with both original model files under `models/`. Build in a fresh source export and keep the comparison scripts in this checkout. The following commands need the original base revision in Git and the [Linux build tools](../../../../../../DESKTOP.md#linux-x86-64).

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/prefix-blocks/dense/partial"
w=$(mktemp -d)
s="$w/src"
mkdir "$s"
base=$(python3 -BS -c 'import json,sys; print(json.load(open(sys.argv[1]))["base"])' "$d/captures.json")
git archive "$base" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/models" "$s/models"
gzip -dc "$d/release.patch.gz" | git -C "$s" apply --no-index --whitespace=error-all -
(cd "$s" && sha256sum -c "$d/after.sha256")
c++ -std=c++17 -O2 -Wall -Wextra -Werror -I"$s/src/desktop" "$d/limit.cpp" -o "$w/limit"
"$w/limit" | cmp - "$d/limit.log"
(cd "$s" && bash scripts/build_desktop.sh)
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
python3 -BS "$d/partial.py" prepare --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
for tag in q3 q2; do
    model=qwen3-4b
    if [[ $tag == q2 ]]; then model=qwen2.5-1.5b; fi
    args=(--model "$model" --source "$s" --pins "$w/launch.sha256")
    f="$w/partial116-$tag"
    cmd=(taskset -c 0,2,4 python3 -BuS "$d/partial.py")
    "${cmd[@]}" check "${args[@]}" --out "$f-check.json" >"$f-check.log" 2>&1
    "${cmd[@]}" check "${args[@]}" --avx2 --out "$f-avx2.json" >"$f-avx2.log" 2>&1
    refs=(--proof "$f-check.json" --fallback "$f-avx2.json")
    "${cmd[@]}" time "${args[@]}" "${refs[@]}" --out "$f-time.json" >"$f-time.log" 2>&1
    python3 -BS "$d/partial.py" audit --pins "$w/launch.sha256" "${refs[@]}" --out "$f-time.json" | cmp - "$f-time.log"
done
~~~
