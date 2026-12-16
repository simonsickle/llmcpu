# Converting JSON records with verified row proposals

[Results](summary.md) · [Statistics and capture hashes](captures.json) · [Build](build.json) · [Source change](release.patch.gz)

The [row planner](../../row-forecast.md) can learn a repeating output format from the target model’s first lines. This experiment lets the planner read field values from a JSON array. For example, given records with `Name` and `City`, the model might put the city first in each line of Python. Once the format aligns, the planner can fill in later lines and let the target model check multiple guesses in a single batch. The model still receives the full prompt. A bad guess discards the rest of its batch.

## Try the example

Use the measured build below. Run the following from the repository root on Linux. Replace `csv` with `code` to request Python statements, or replace `qwen2.5-1.5b` with `qwen3-4b` for the larger model.

~~~bash
d=results/desktop/row-forecast/json
prompt=$(python3 -BS "$d/records.py" question --case csv)
LLMCPU_Q4_GEMV4=1 python3 scripts/local.py qwen2.5-1.5b "$prompt" \
    --draft splice --draft-tokens 127 --threads 3 --ctx 2048 --steps 256 --weights mapped
~~~

For the original splice path add `LLMCPU_JSON_ROWS=0` before `python3`. For direct greedy decoding omit `--draft splice --draft-tokens 127`. The [measurement driver](records.py) runs several requests on each server to separate request time from launch costs. Its splice settings allow 127 proposals per target pass.

Put the array after a blank line separating it from the instructions. Use a plain array without a Markdown fence. The parser recognizes 4 through 2,048 flat objects with the same one through eight fields in the same order. Keys and values must be strings of 1 through 128 printable ASCII bytes without escapes or outer spaces. Each object needs distinct keys and distinct values. The source limit is 256 KiB. Normal launch and context limits still apply. Unsupported input goes to the existing row matcher.

## What the checks cover

The [native probe](native.py) checks the parser, truncation, limits, unsupported values, proposal alignment, mismatch handling, disabled paths and resets. Its [transcript](native.log) covers optimized and sanitized builds with a byte tokenizer. The [build verifier](build.py) checks that the row planner and the generated speculative decoder both depend on the modified header. It also checks the JSON controls in the compiled planner and server.

The model trials use the original mapped Q4_K_M downloads on Linux with three workers on CPUs 0, 2 and 4, a 2,048-token slot and greedy decoding. Prompt reuse is disabled. The automatic diagnostic requires four-row AVX-512 VNNI decoding. The other diagnostic disables AVX-512 and VNNI on the same host. Every setting starts and ends with a short question about a capital city. An arithmetic question helps check that the JSON parser stays out of unrelated requests.

Both conversion tasks use the same 16 records and allow 256 output tokens. The CSV answer must have the header `Name,City` followed by all pairs in order, one per line. The Python answer must contain one print statement per pair, beginning with `print("Paris: Amina")`. Both checks require a natural stop and exact text, allowing one final newline. The tests preserve incorrect answers and show the strict grade separately from agreement with direct decoding.

The [score protocol](../../grammar-qwen/forecast/serve/schema_protocol.py) checks the target graph and identifies each committed decision. For each CPU path, all three settings must have the same prompt IDs, generated IDs, text and stopping reason. The [collector](collect.py) independently reads the per-graph digests and counts matches to direct generation. Each digest covers 151,936 FP32 vocabulary values. A different graph shape can change a score vector while leaving the greedy choice unchanged. The score tables record these differences and exclude unconsumed proposal positions.

## Timing

Each model requires both diagnostics before timing. Six rounds use all six launch orders for direct decoding, original splice and JSON splice. The CSV and Python requests alternate which one runs first. The new servers receive the warm-up question, both conversions and the reset question. Timings exclude startup, warm-up and reset. The timing run keeps delivered-ID tracing and omits vocabulary score logging. Results include the full request interval, wait for the first visible text and longest gap between output chunks. Several tokens can arrive together.

## Verify offline

Use Python 3.11 or newer from the repository root. Keep the earlier measurements in place. The collector uses the [shared archive writer](../../batching/prefix-blocks/dense/partial/collect.py) to replay the original records and logs. Add `--complete` to require all six captures. With the original Git history, `--history` checks 358 [parent files](parent.sha256) at the [measured revision](base.txt) and verifies the [three changed files](after.sha256) using both the archived patch and the [generator](patch.py).

~~~bash
set -euo pipefail
d=results/desktop/row-forecast/json
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_records.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on Linux

Use the [Linux desktop prerequisites](../../../../DESKTOP.md#linux-x86-64), llama.cpp b13171 at `.deps/llama.cpp` and the two model downloads under `models`. Use an idle AVX-512 VNNI host with CPUs 0, 2 and 4 available, an executable temporary directory and the AddressSanitizer and UndefinedBehaviorSanitizer runtimes. Create a new launch manifest because compiler and build paths can affect the binary hash.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/row-forecast/json"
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
ninja -C "$s/build/linux" -j3 llama-server fit-screen
python3 -BS "$d/native.py" --source "$s" | cmp - "$d/native.log"
cp "$d"/{parent,source,before,after}.sha256 "$w/"
gzip -dc "$d/release.patch.gz" >"$w/release.patch"
python3 -BS "$d/build.py" --files "$w" --source "$s" >"$w/build.json"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
p="$w/launch.sha256"
cmd=(taskset -c 0,2,4 python3 -BuS "$d/records.py")
args=(--source "$s" --pins "$p")
for mode in prepare preflight; do
    "${cmd[@]}" "$mode" "${args[@]}" --server-sha "$server"
done
for phase in check avx2 time; do
    for key in q2 q3; do
        run="$w/json196-$key"
        refs=()
        opts=()
        action=$phase
        if [[ $phase == avx2 ]]; then action=check; opts=(--avx2); fi
        if [[ $phase == time ]]; then refs=(--proof "$run-check.json" --fallback "$run-avx2.json"); fi
        "${cmd[@]}" "$action" --model "$key" "${args[@]}" "${opts[@]}" "${refs[@]}" \
            --out "$run-$phase.json" >"$run-$phase.log" 2>&1
        python3 -BS "$d/records.py" audit --pins "$p" --out "$run-$phase.json" \
            "${refs[@]}" | cmp - "$run-$phase.log"
    done
done
~~~
