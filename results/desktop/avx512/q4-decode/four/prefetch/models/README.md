# Do the Q4_K prefetch gains carry over to real models?

[Results](summary.md) · [Statistics and capture hashes](captures.json) · [Build receipt](build.json) · [Source change](release.patch.gz)

A [one-worker trial](../README.md) screened six ways to prefetch mapped Q4_K weights. Two met the thresholds for a model trial. Across the six streaming shapes the geometric mean of the paired speed ratios was 1.1290× for `t0_2` and 1.0602× for `t1_6`. The [collector](collect.py) rechecks all 686 screening observations before comparing those two hints with the [four-row baseline](../../README.md) on Qwen2.5 1.5B and Qwen3 4B.

## Selecting a kernel

All three settings request `LLMCPU_Q4_GEMV4=1` and read Q4_K_M weights from the original GGUF. These are the settings in the measured build.

| Setting | `LLMCPU_Q4_PREFETCH` | What happens on eligible rows |
| --- | --- | --- |
| A, `x4` | Unset | Four weight streams with no explicit prefetch |
| B, `t0_2` | `t0_2` | T0 hint two blocks ahead, 288 bytes |
| C, `t1_6` | `t1_6` | T1 hint six blocks ahead, 864 bytes |

For example, after building the measured version, run a question on Linux from that source tree.

~~~bash
LLMCPU_Q4_GEMV4=1 LLMCPU_Q4_PREFETCH=t0_2 python3 scripts/local.py qwen2.5-1.5b \
    "What is a CPU cache?" --threads 3 --ctx 2048 --weights mapped --steps 48
~~~

The [dispatcher](patch.py) selects a hint only for an eligible dense projection with one input, contiguous Q4_K rows, AVX-512 VNNI and the four-row kernel enabled. It needs at least eight rows and space for the prepared activation. A width shorter than the selected distance falls back to the original loop. Unknown hint settings also leave the loop unchanged. The two candidate loops request bytes 16 and 80 of the future block on each weight stream. They suppress hints on the last group of four rows and handle leftover rows with the same single-row kernel as the baseline. The CPU can ignore these hints.

## Checks before timing

* The [native test](native.py) compares 49,536 FP32 outputs per kernel across 288 guarded views against the screening trial’s single-row reference. It also checks dispatch through 18 controls including disabled operators, unsupported values and AVX2. The [transcript](native.log) records these checks.
* The [build verifier](build.py) compares all three loops with the [screening object](../receipt.json). It checks the compiled assembly object and the two linked Linux programs. The comparison preserves instruction bytes except for PC-relative displacements to 12 vector constants. It checks the corresponding 64-byte values in load order and verifies each hint address. The [baseline Windows ABI protocol](../../windows/README.md) is a separate check. All model timings here use Linux.
* The [model driver](ahead.py) validates prompt IDs, output IDs, response text, stop reasons, cache work and each full vector of 151,936 FP32 vocabulary scores by digest. Every setting must match the [earlier four-row trace](../../summary.md) on its own CPU path. The AVX-512 diagnostic checks the warm-up and both questions. The AVX2 diagnostic checks the warm-up and shorter question with all three settings falling back to AVX2. Both diagnostics are required for the same model and build before timing.

## How to read the clocks

Each round starts three fresh servers in sequence, using three workers on Linux CPUs 0, 2 and 4 and a single 2,048-position slot. Each server answers a short arithmetic warm-up, explains a CPU cache in 48 tokens and writes a library newsletter update in 64 tokens. The latter two requests ignore EOS and can truncate a reply. The checks measure computational agreement and speed. They do not grade the answers.

| Round | Launch order | First measured request |
| ---: | --- | --- |
| 1 | A B C | Cache |
| 2 | A C B | Newsletter |
| 3 | B C A | Cache |
| 4 | B A C | Newsletter |
| 5 | C A B | Cache |
| 6 | C B A | Newsletter |

Every setting occupies every position once for each request order. The [timing records](captures.json) give both comparisons to `x4` and a direct comparison of the two hints. Each pair shares the round and request order. A ratio above one favors the second setting. The clock starts at HTTP submission and excludes server launch, tokenization and warm-up. Verifying each GGUF’s hash can warm the filesystem cache. The model still processes every prompt without prefix reuse. All timed answers must match the automatic diagnostic with score tracing off.

**First token** measures the wait for the first token. **First to last** measures the subsequent token arrivals. **Complete request** includes stream closure. **Server decode** comes from the server’s own time field. The two-request total sums each interval before computing paired ratios. **Longest token gap** measures the largest gap between consecutive tokens in the same answer. Its two-request total takes the larger of the two maxima. It excludes the wait between replies.

## Verify offline

Keep the previous studies in place. From the repository root with Python 3.11 or later, run the following commands without weights or a compiled server. Add `--complete` to require all six reports. In the original Git history, `--history` checks all 358 [parent files](parent.sha256) at the [recorded revision](base.txt). It verifies the [four source edits](after.sha256) by independently applying the archived patch and the regenerated patch.

~~~bash
set -euo pipefail
d=results/desktop/avx512/q4-decode/four/prefetch/models
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_ahead.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on Linux

Use the [desktop prerequisites](../../../../../../../DESKTOP.md#linux-x86-64), GNU Binutils, llama.cpp b13171 in `.deps/llama.cpp`, the two model packages in `models` and an idle AVX-512 VNNI host with logical CPUs 0, 2 and 4 available. The checks need an executable temporary directory. Use a compatible GNU assembler and compiler for the exact machine-code comparison. Paths and tool versions can change the overall binary digest. Keep the new reports and launch manifest together.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/avx512/q4-decode/four/prefetch/models"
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
cmd=(taskset -c 0,2,4 python3 -BuS "$d/ahead.py")
args=(--source "$s" --pins "$p")
for mode in prepare preflight; do
    "${cmd[@]}" "$mode" "${args[@]}" --server-sha "$server"
done
for phase in check avx2 time; do
    for key in q2 q3; do
        run="$w/ahead198-$key"
        refs=()
        opts=()
        action=$phase
        if [[ $phase == avx2 ]]; then action=check; opts=(--avx2); fi
        if [[ $phase == time ]]; then refs=(--proof "$run-check.json" --fallback "$run-avx2.json"); fi
        "${cmd[@]}" "$action" --model "$key" "${args[@]}" "${opts[@]}" "${refs[@]}" \
            --out "$run-$phase.json" >"$run-$phase.log" 2>&1
        python3 -BS "$d/ahead.py" audit --pins "$p" --out "$run-$phase.json" \
            "${refs[@]}" | cmp - "$run-$phase.log"
    done
done
~~~
