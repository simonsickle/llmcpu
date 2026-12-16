# A 16-row AVX-512 tile for mapped Q4_K prompts

[Results](summary.md) · [Per-pair statistics](captures.json) · [Source changes](release.patch.gz) · [Build record](build.json)

This test compares two ways to multiply the original Q4_K weights by a batch of Q8_K inputs on a CPU. A uses the existing tile of eight rows by 16 inputs. B sets `LLMCPU_FOLD4_W16=1` in the [test build](source.sha256). Its [assembly](kernel.inc) puts one output row in each of 16 vector lanes and processes eight inputs at a time. This lets the integer dot product use signed inputs directly and reduces padding for short prompts.

The [selector](patch.py) requires full-width AVX-512 VNNI, a dense Q4_K matrix and a tile whose output row count is divisible by 16. It considers input widths up to 2,560. For wider inputs up to 9,728, it requires at most 40 prompt positions in the tile, with the final group occupying one to eight positions of a 16-position block. If a pair of input sums overflows a signed 16-bit value, the original path recomputes that tile. Routed experts, repacked weights and Q5_K use their original paths.

## What ran

The [driver](prefill.py) reuses the [earlier server protocol](../../q4-decode/four/README.md) with Qwen2.5 1.5B and Qwen3 4B Q4_K_M, one mapped 2,048-position slot and three Linux workers on logical CPUs 0, 2 and 4. The two settings use the same executable and GGUF. Prompt caching, drafts and the four-row decoder switch stay off. Each server first answers an arithmetic question. The main workload takes the last N token IDs of a formatted prompt about library hours and generates four greedy tokens with EOS ignored. These suffixes can start mid-sentence. This experiment measures prefill and the wait for a response. It does not judge the quality of those four tokens.

* Both settings must agree on every input, generated ID, stop condition, output text and full FP32 vocabulary digest for each checked decision. The automatic check covers 8, 9, 16, 24, 32, 33, 128, 256, 257, 512, 513 and 697 input IDs. Two isolated B launches check the new kernel’s first-use marker and scores specifically at 8 and 16 inputs.
* An AVX2 control repeats the comparison with 8, 33, 128 and 513 inputs. Neither setting can use the new tile in this control. The score comparison is within each CPU setting.
* The [native tests](native.py) include a [guarded tile comparison](check.cpp), an input-sum overflow in the last block, fused and separate FP32 arithmetic, signed zeros, controls that disable dispatch and a restricted object check. The [transcript](native.log) also covers Win64 assembly calls made on Linux. Native Windows execution is outside this test.

## Timing

Both score checks must pass before timing. Six pairs start fresh servers in AB, BA, BA, AB, AB, BA order. Both servers in a pair run the same sequence of eight lengths. Three rotations and their reversals vary request order. The timed runs omit score and token tracing and must reproduce the checked requests and answers. Reading and hashing the GGUF beforehand can warm file pages.

The server reports prompt processing time. The client measures elapsed time from submitting the token IDs until the first streamed token and until the end of the response. These clocks exclude server startup, template application, tokenization and the warm-up. The [collector](collect.py) recomputes these intervals, prompt rates, pairwise ratios, wins and order splits from the original records. The speed comparisons concern CPU execution on this host.

## Verify offline

Use Python 3.11 or later on Linux from the repository root. The checks use the archived files without a model or executable. Add `--complete` to require both models and all six records. Add `--history` in a checkout containing the [base commit](base.txt) to compare the [parent sources](parent.sha256) with Git and verify both the archived patch and [generator](patch.py) against the [three changed files](after.sha256).

~~~bash
set -euo pipefail
d=results/desktop/avx512/q4-prompt/wide
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_prefill.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on a compatible CPU

Use the [Linux desktop prerequisites](../../../../../DESKTOP.md#linux-x86-64), llama.cpp b13171 at `.deps/llama.cpp`, the same two GGUFs under `models` and a machine with AVX-512 VNNI. Run from the project root in Bash. The four-row study must be present. Use an empty directory for each build. Binary hashes can depend on the compiler and build path.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/avx512/q4-prompt/wide"
w=$(mktemp -d)
s="$w/src"
mkdir -p "$s/.deps"
git archive "$(cat "$d/base.txt")" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/.deps/llama.cpp" "$s/.deps/llama.cpp"
ln -s "$PWD/models" "$s/models"
ln -s "$PWD/results" "$s/results"
(cd "$s" && sha256sum -c --quiet "$d/parent.sha256")
gzip -dc "$d/release.patch.gz" | git -C "$s" apply --no-index --whitespace=error-all -
(cd "$s" && sha256sum -c --quiet "$d/source.sha256")
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ninja -C "$s/build/linux" -j3 check-kquants llama-server fit-screen
python3 -BS "$d/native.py" --source "$s" | cmp - "$d/native.log"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
cp "$d"/{parent,source,before,after}.sha256 "$w/"
python3 -BS "$d/prefill.py" prepare --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
python3 -BS "$d/prefill.py" preflight --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
for tag in q2 q3; do
    args=(--model "$tag" --source "$s" --pins "$w/launch.sha256")
    cmd=(taskset -c 0,2,4 python3 -BuS "$d/prefill.py")
    f="$w/fold141-$tag"
    "${cmd[@]}" check "${args[@]}" --out "$f-check.json" >"$f-check.log" 2>&1
    "${cmd[@]}" check "${args[@]}" --avx2 --out "$f-avx2.json" >"$f-avx2.log" 2>&1
    refs=(--proof "$f-check.json" --fallback "$f-avx2.json")
    "${cmd[@]}" time "${args[@]}" "${refs[@]}" --out "$f-time.json" >"$f-time.log" 2>&1
    python3 -BS "$d/prefill.py" audit --pins "$w/launch.sha256" "${refs[@]}" --out "$f-time.json" | cmp - "$f-time.log"
done
~~~
