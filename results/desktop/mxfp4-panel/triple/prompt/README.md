# Processing GPT-OSS 20B prompts with 16 positions per expert product

[Results](summary.md) · [Build receipt](build.json) · [Source change](release.patch.gz) · [Statistics and capture hashes](captures.json)

A long prompt can send dozens of positions to the same expert. The [three-row AVX-512 VNNI kernel](../README.md) reuses prepared weights across two panels of eight inputs. In the [one-worker sweep](../groups/README.md) it won 136 of 144 pairs at 32 or more positions. The geometric mean of the speed ratios was 1.1926×. At 16 positions it won only 17 of 48 pairs. The [collector](collect.py) verifies those screening results before replaying the model trial.

## Which products change

A uses the normal mapped MXFP4 path. B adds `LLMCPU_MX_TRIPLE=1` in the same executable. Eligibility requires a strip of 64 or 128 rows, width 2,880, stride 1,530 bytes and at least 32 positions assigned to the expert. A complete group of 16 positions can use the three-row kernel. Smaller tails and declined products retain the ordinary path. The model still selects the experts and evaluates the complete prompt.

The [source generator](patch.py) adds byte-identical copies of the [screened header](../triple.hpp) and [assembly](../triple.inc). The [build check](build.py) compares the compiled instructions and referenced constants against the screened kernel. The [native tests](native.py) cover guarded inputs, signed-byte fallback, an AVX2-only compile and 108 expert graphs under 12 control settings. See the [test harness](check.cpp) and [log](native.log).

## What is checked

Both settings use the original mapped GPT-OSS 20B MXFP4 GGUF, one 2,048-position slot, a 512-token microbatch and three Linux CPU workers on logical CPUs 0, 2 and 4. The [driver](prompt.py) supplies fixed prefixes of a previously recorded [directory question](../../../batching/prefix-blocks/gpt-oss/extended/README.md). Prefixes can end mid-question. Prompt reuse is off and every request processes all input positions.

The automatic diagnostic uses 16, 128 and 767 input tokens and generates eight greedy tokens per request. The AVX2 diagnostic uses 16 and 256 input tokens and generates two tokens per request. All requests ignore natural stops. Each diagnostic compares both settings within its CPU path on input and generated token digests, text digests, stop reason and the full vector of 201,088 FP32 vocabulary scores at every decision. The driver checks the generated tokens and score trace before saving the digests. The archive omits generated text and token IDs. This fixed-work comparison does not grade answer quality.

The automatic check and timing run require the new kernel to report its first successful use on the 128- or 767-token prompt in B. Neither A nor the AVX2 fallback may emit that marker. The marker establishes that the kernel ran. It cannot show how many operations used it.

## Timing

Timing requires both diagnostics. Two local servers remain running, one per setting. Only one receives a request at any instant. Both servers first process 16, 128 and 767 tokens in separate warm-up requests. The driver then sends six pairs at 128 tokens followed by six pairs at 767 tokens. Each length uses AB, BA, BA, AB, AB, BA order. The timed answers must reproduce the automatic diagnostic with score tracing disabled.

The client clock starts at HTTP submission. The first-token interval includes processing the prompt. First to last covers seven subsequent token arrivals. Complete request time includes stream closure. The server separately reports prompt and decode durations. These clocks exclude tokenization and server startup.

This model occupies about 11.28 GiB on disk. The Linux guest has 16 GiB of RAM shared with the filesystem cache, temporary build files and other processes. Reading the GGUF to verify its hash can warm file pages. The experiment does not explicitly evict model pages or ensure the entire file stays resident. Weight reads, expert routing and scheduling can all affect elapsed time. One worker’s synthetic speed ratio cannot predict the full-model result.

## Verify offline

Keep the previous studies in the repository. Run from the repository root with Python 3.11 or newer. These commands require no model or executable. The collector uses the [shared archive writer](../../../batching/prefix-blocks/dense/partial/collect.py) to verify raw records and their console logs. Add `--complete` to require both checks and the timing run. With the original Git history, `--history` checks all 358 [parent files](parent.sha256) at the [recorded revision](base.txt) and requires both the archived and regenerated patches to reproduce the [eight changed paths](after.sha256).

~~~bash
set -euo pipefail
d=results/desktop/mxfp4-panel/triple/prompt
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_prompt.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on Linux

Use the [desktop prerequisites](../../../../../DESKTOP.md#linux-x86-64), GNU Binutils, llama.cpp b13171 under `.deps/llama.cpp` and the GPT-OSS 20B download under `models/gpt-oss-20b`. Use an otherwise idle AVX-512 VNNI host with logical CPUs 0, 2 and 4 available and enough memory for two mapped servers. The parked server check uses Linux process accounting with `getconf CLK_TCK` equal to 100. Compilers and build paths can affect executable hashes. Keep the new reports and launch manifest together.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/mxfp4-panel/triple/prompt"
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
ninja -C "$s/build/linux" -j3 check-kquants llama-server fit-screen
python3 -BS "$d/native.py" --source "$s" | cmp - "$d/native.log"
cp "$d"/{parent,source,before,after}.sha256 "$w/"
gzip -dc "$d/release.patch.gz" >"$w/release.patch"
python3 -BS "$d/build.py" --files "$w" --source "$s" >"$w/build.json"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
p="$w/launch.sha256"
cmd=(taskset -c 0,2,4 python3 -BuS "$d/prompt.py")
args=(--source "$s" --pins "$p")
for mode in prepare preflight; do
    "${cmd[@]}" "$mode" "${args[@]}" --server-sha "$server"
done
run="$w/mx205"
"${cmd[@]}" check "${args[@]}" --out "$run-check.json" >"$run-check.log" 2>&1
"${cmd[@]}" check "${args[@]}" --avx2 --out "$run-avx2.json" >"$run-avx2.log" 2>&1
refs=(--proof "$run-check.json" --fallback "$run-avx2.json")
"${cmd[@]}" time "${args[@]}" "${refs[@]}" --out "$run-time.json" >"$run-time.log" 2>&1
for phase in check avx2 time; do
    extra=()
    if [[ $phase == time ]]; then extra=("${refs[@]}"); fi
    python3 -BS "$d/prompt.py" audit --pins "$p" --out "$run-$phase.json" \
        "${extra[@]}" | cmp - "$run-$phase.log"
done
~~~
