# Qwen3 0.6B decoding with and without Q8_0 prefetch

[Model results](summary.md) · [All ratios and capture digests](captures.json) · [Build receipt](build.json) · [Source change](release.patch.gz)

A [one-worker experiment](../README.md) tested four combinations of prefetch hints and two-block loop unrolling. Two qualified for a full model comparison. Across six streaming shapes, `t0_8` won 49 of 60 pairs with a geometric mean of 1.1281×. `t1_16` won 44 of 60 with a mean of 1.0821×. The [collector](collect.py) verifies the original checks, all 450 measured intervals and both qualifying decisions.

Each of the four settings below runs the same CPU executable and the same Qwen3 0.6B Q8_0 model. Comparing C or D with B shows the incremental effect of including the hints in the unrolled loop. Comparing them with A measures the combined change.

| Setting | `LLMCPU_Q8_PREFETCH` | Loop on eligible strips |
| --- | --- | --- |
| A, `plain` | Unset | Original eight rows, one block per iteration |
| B, `unroll` | `unroll` | Two blocks at a time, no software prefetch |
| C, `t0_8` | `t0_8` | Two blocks, T0 eight blocks ahead (272 bytes) |
| D, `t1_16` | `t1_16` | Two blocks, T1 sixteen blocks ahead (544 bytes) |

The [new path](patch.py) applies to dense, single-input projections on AVX-512 VNNI with tightly packed Q8_0 rows of width 1,024, 2,048 or 3,072. The hinted loops request one future address per weight stream every two blocks. The last group of eight rows in each strip runs the ordinary kernel, leaving room for hints that cross a row boundary. Scalar tails and the signed activation exception retain their earlier handling. Unknown settings leave the original loop selected. The hardware may ignore a hint.

To try C with the patched executable, run from its source tree on Linux.

~~~bash
LLMCPU_Q8_PREFETCH=t0_8 python3 -BS scripts/local.py qwen3-0.6b \
    "What is a CPU cache?" --tuned-ops --weights mapped --ctx 2048 \
    --threads 3 --batch-threads 3 --steps 48
~~~

## Checks before timing

The [build verifier](build.py) and [instruction comparison](identity.py) rebuild the screened assembly and check the integrated object, `check-kquants` and `llama-server`. They compare instruction bytes and referenced constants, accounting for link-time address changes. Removing the eight prefetch instructions and adjusting the loop branch in either screened candidate must reproduce B exactly.

The [native checks](native.py) exercise 165 protected views, 4,032 guarded dispatch comparisons, 114 GGML graphs and an AVX2-only dispatcher build. The [test harness](check.cpp) counts calls to the four kernels, including the final groups that use the original loop. The [log](native.log) covers 19 controls including invalid options, disabled paths and forced AVX2.

The [model driver](stream.py) tests `mapped` and `repack` separately. The former explicitly requests memory mapping without repacking. The latter permits the runtime to repack. The table records whether each server actually reported a `CPU_REPACK` model buffer and which kernels ran. A weight option alone cannot establish use of a particular kernel.

Each diagnostic checks three prompts under all four settings. The inputs use the [earlier chat questions](../../../avx512/q4-decode/four/README.md) with the small model’s empty reasoning block. The CPU cache question has 32 input tokens and generates 48. The library newsletter has 278 inputs and generates 64. These two requests ignore natural stops and can end mid-sentence. Each setting must match on input and output IDs, text, stop conditions and all 151,936 FP32 vocabulary scores by digest at every decision. This checks agreement within each CPU path and weight option. It does not grade answer quality.

The initial untimed diagnostic stopped on its first arithmetic warm-up. The 16-token limit inherited from Qwen3 4B cut off the smaller model's explanation. With a 32-token limit, both weight options in the original loop returned `2 plus 2 equals 4. So, the answer is **4**.` and stopped naturally. We fixed the check to require that exact reply and all 18 IDs including the end of turn, then restarted the diagnostics before any timing. The warm-up still uses 25 input tokens. Neither timed question changed.

## Request order and clocks

Both the automatic and AVX2 diagnostics must pass for the same build and weight option before timing. The trial keeps four servers running, each with three workers on Linux CPUs 0, 2 and 4, a 2,048-position slot and tuned attention. Only one server processes a request at a time. The driver records CPU time on all three idle servers. Every server runs the three setup requests before the measured rounds. Each turn processes all prompt tokens again, with no prefix reuse. Timed outputs must match the automatic diagnostic with score logging disabled.

| Round | Order | Requests at each setting |
| ---: | --- | --- |
| 1 | A B D C | Cache, newsletter |
| 2 | B C A D | Newsletter, cache |
| 3 | C D B A | Cache, newsletter |
| 4 | D A C B | Newsletter, cache |
| 5 | D A C B | Cache, newsletter |
| 6 | C D B A | Newsletter, cache |
| 7 | B C A D | Cache, newsletter |
| 8 | A B D C | Newsletter, cache |

For each question order, every setting occupies each position once and every ordered pair of neighboring settings occurs once. Each comparison uses eight pairs, four in each relative order. The primary generation interval spans the first through last streamed tokens. It covers 47 and 63 generation steps respectively. A combined rate divides 110 by the median sum of both intervals in seconds. The other clocks measure time to the first token, complete HTTP requests, and server-reported prompt and decode times. Startup, tokenization, setup and GGUF hash verification are outside the clocks. Reading the model to verify its hash can warm the filesystem cache.

## Verify offline

Keep the previous studies in place. The archived driver accepts the weight option as its `--model` argument. The model itself is fixed. From the repository root with Python 3.11 or later, run the following commands without weights or a compiled server. Add `--complete` to require all six reports. In the original Git history, `--history` checks all 358 [parent files](parent.sha256) at the [recorded revision](base.txt). It verifies the [four source edits](after.sha256) by independently applying the archived patch and the regenerated patch.

~~~bash
set -euo pipefail
d=results/desktop/q8-rows/prefetch/serve
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_stream.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on Linux

Use the [desktop prerequisites](../../../../../DESKTOP.md#linux-x86-64), GNU Binutils, llama.cpp b13171 in `.deps/llama.cpp`, `models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf` and an idle AVX-512 VNNI host with logical CPUs 0, 2 and 4 available. The checks need an executable temporary directory. Use a compatible GNU assembler and compiler for the exact machine-code comparison. Paths and tool versions can change the overall binary digest. Keep the new reports and launch manifest together.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/q8-rows/prefetch/serve"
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
cmd=(taskset -c 0,2,4 python3 -BuS "$d/stream.py")
args=(--source "$s" --pins "$p")
for mode in prepare preflight; do
    "${cmd[@]}" "$mode" "${args[@]}" --server-sha "$server"
done
for phase in check avx2 time; do
    for key in mapped repack; do
        run="$w/hint206-$key"
        refs=()
        opts=()
        action=$phase
        if [[ $phase == avx2 ]]; then action=check; opts=(--avx2); fi
        if [[ $phase == time ]]; then refs=(--proof "$run-check.json" --fallback "$run-avx2.json"); fi
        "${cmd[@]}" "$action" --model "$key" "${args[@]}" "${opts[@]}" "${refs[@]}" \
            --out "$run-$phase.json" >"$run-$phase.log" 2>&1
        python3 -BS "$d/stream.py" audit --pins "$p" --out "$run-$phase.json" \
            "${refs[@]}" | cmp - "$run-$phase.log"
    done
done
~~~
