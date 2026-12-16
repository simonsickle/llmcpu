# Testing four-row Q4_K decoding

[Results](summary.md) · [Per-pair statistics](captures.json) · [Tested change](release.patch.gz) · [Build receipt](build.json)

This experiment runs Qwen2.5 1.5B and Qwen3 4B on the original mapped Q4_K_M files. Both settings use the same Linux server with three workers on logical CPUs 0, 2 and 4. Only B sets `LLMCPU_Q4_GEMV4=1`. Use the [measured sources](source.sha256) for this flag.

A uses the existing single-row loop. B lets four rows share a prepared activation and a vector of quantization headers. The [assembly](kernel.inc) keeps the original integer dot products and floating-point reduction order. The new path requires a dense, contiguous Q4_K projection with one input, AVX-512 VNNI and at least eight rows in the strip. It handles complete groups of four. Remaining rows use the original function. The switch leaves routed experts, the final column of a larger prompt, repacked weights and AVX2 dispatch alone.

## What ran

The [native checks](native.py) compare the generated machine code against stock dot products. The [dispatch harness](check.cpp) wraps both assembly entries and activation preparation. Its controls include forced AVX2, disabled kernels and invalid switch values. It also compiles the dispatcher with `LLMCPU_TEST_AVX2_ONLY` and checks that this object has no reference to the four-row function. The [transcript](native.log) records each successful control.

The [model driver](gemv.py) starts a fresh server for each setting. It first compares generated token IDs, stop conditions, delivered text and full vocabulary score digests for A and B. Automatic dispatch must reach the four-row entry only for B. The AVX2 check repeats the warm-up and the shorter question, with the four-row entry disabled by CPU dispatch in both cases. Score agreement is tested within each CPU path. A matching answer does not establish factual accuracy.

Both score checks are prerequisites for timing. Each launch starts with a short arithmetic question that must return 4 and stop naturally. The two timed questions ask for an explanation of CPU caching (48 generated tokens) and a library newsletter update (64). These fixed-length requests ignore the end-of-sequence signal. They can stop mid-sentence. The request order reverses on even pairs. Six server pairs run in AB, BA, BA, AB, AB, BA order. The timed requests omit vocabulary traces and must reproduce the checked responses.

The driver uses one mapped 2,048-token slot without prompt reuse or a draft model. It applies the chat template and tokenizes each question before submitting it to `/completion`. The client clocks exclude these setup calls, server startup and the arithmetic warm-up. Each launch starts with the same three CPU workers. Verifying the weight file before the comparison can warm the filesystem cache.

* Time to first token starts at HTTP submission and ends at the first streamed token.
* First to last token measures the rest of the visible stream. Across both requests this covers 47 + 63 intervals.
* Complete request time spans submission through the end of the response.
* Server decode uses the server’s own predicted time.

The [collector](collect.py) independently derives the ratios, per-order medians, wins and aggregate comparisons from every timing vector. It adds the two intervals within each launch before comparing combined times. Each comparison uses the same CPU, engine and weight file. These measurements do not compare GPU inference.

## Check offline

From the project root with Linux and Python 3.11 or later, run the commands below. No weights or executable are required. Add `--complete` to require all six records. The [archive writer](../../../batching/prefix-blocks/dense/partial/collect.py) checks every compressed source and transcript against the archived digests. The [build checker](build.py) records CMake options, object digests and the translation units that include the changes.

~~~bash
set -euo pipefail
d=results/desktop/avx512/q4-decode/four
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/test_gemv.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

In a checkout containing the [base revision](base.txt), add `--history` to check the [parent sources](parent.sha256) and apply the patch in two temporary directories. One copy uses the archived patch, the other [regenerates it](patch.py). Both must match the [six changed files](after.sha256).

## Run a new comparison

Use the [Linux desktop prerequisites](../../../../../DESKTOP.md#linux-x86-64), llama.cpp b13171 checked out at `.deps/llama.cpp`, the two GGUFs under `models` and a host with AVX-512 VNNI. The example uses Bash. Generated paths, tool versions and executable digests can differ. Keep a separate directory and launch manifest for each build.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/avx512/q4-decode/four"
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
python3 -BS "$d/gemv.py" prepare --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
python3 -BS "$d/gemv.py" preflight --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
for tag in q2 q3; do
    args=(--model "$tag" --source "$s" --pins "$w/launch.sha256")
    cmd=(taskset -c 0,2,4 python3 -BuS "$d/gemv.py")
    f="$w/gemv131-$tag"
    "${cmd[@]}" check "${args[@]}" --out "$f-check.json" >"$f-check.log" 2>&1
    "${cmd[@]}" check "${args[@]}" --avx2 --out "$f-avx2.json" >"$f-avx2.log" 2>&1
    refs=(--proof "$f-check.json" --fallback "$f-avx2.json")
    "${cmd[@]}" time "${args[@]}" "${refs[@]}" --out "$f-time.json" >"$f-time.log" 2>&1
    python3 -BS "$d/gemv.py" audit --pins "$w/launch.sha256" "${refs[@]}" --out "$f-time.json" | cmp - "$f-time.log"
done
~~~
