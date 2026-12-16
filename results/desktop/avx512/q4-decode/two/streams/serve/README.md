# Two simultaneous Qwen2.5 1.5B requests on a CPU

[Model results](summary.md) · [Paired measurements](captures.json) · [Build receipt](build.json) · [Source patch](release.patch.gz)

This study asks whether three CPU workers can finish two simultaneous answers sooner by reading Q4_K weights in four independent streams. Both requests use the same memory-mapped Qwen2.5 1.5B Instruct Q4_K_M model. Each request has its own context and output stream.

## Why these kernels

The [single-worker experiment](../summary.md) measured synthetic projections. All four split-stream variants qualified for a model trial. We chose the version without software prefetch and the version with the highest geometric mean across six streaming shapes. This gives three settings in the [same executable](build.json).

| Setting | `LLMCPU_Q4_TWO` | Weight traversal | Earlier streaming ratio vs original |
| --- | --- | --- | ---: |
| A, `plain` | Unset | One weight row per call, two inputs | 1.0000× |
| B, `split` | `split` | Four streams, one row from each per iteration | 1.3008× |
| C, `t0_2` | `t0_2` | Same streams, T0 prefetch two blocks ahead | 1.4307× |

The two experimental loops use the existing 704-byte activation panel for each pair of 256-column blocks. They read the original 144-byte Q4_K weight blocks. The T0 loop requests both 64-byte payloads of the future block in each stream. It switches to the ordinary split loop for the last group or if the width is below two blocks. The processor may ignore prefetch requests. Comparing C with B measures the incremental effect of the prefetch path.

The [patch generator](patch.py) limits this path to a complete, contiguous, two-input dense projection on AVX-512 VNNI. The worker must own at least eight rows in a multiple of four. At most 209 blocks fit the existing scratch panel. The output ranges must be disjoint and must leave inputs and weights intact. Wider prompts with a two-input tail, expert calls, repacked weights and unsupported CPUs keep the existing paths. The [driver](pairs.py) sets the experimental switch directly in each server process at launch.

## Evidence

The [build verifier](build.py) checks the Release configuration, generated sources, compiler commands and Ninja dependencies. The [ELF comparison](identity.py) uses the [screen receipt](../receipt.json) and its [assembly verifier](../capture.py). It checks the packer, the original two-input product and both new loops in the assembly object, `check-kquants` and `llama-server`. It resolves each RIP-relative load, hashes the referenced 64-byte tables in access order and normalizes the displacement bytes for the instruction comparison. Each new loop has 17 table loads. Three branches in the T0 loop must reach the unhinted group inside `split`.

The [native tests](native.py) use [linker wrappers](check.cpp) to count entries, compare scores against stock Q4_K products and check declined requests before any write. The [log](native.log) covers 805 protected views, 20 settings and 264 GGML graphs. Two runs replace the dispatcher with an AVX2-only object while keeping the rest of the release archive linked.

The model checks run under automatic dispatch and again with AVX-512 and VNNI disabled. Within each CPU setting a one-slot reference answers both questions in sequence. A, B and C must reproduce its prompt IDs, generated IDs, text, stop conditions and SHA-256 digest of all 151,936 FP32 vocabulary scores at each output position. This covers 19,447,808 scores per setting. A trace message confirms actual use of a selected kernel. The message is emitted once and cannot establish the number of matrix products.

The two [chat prompts](../../../four/gemv.py) ask for a CPU cache explanation and a library newsletter update. The newsletter prompt ends after Tuesday. The [original token records](../../../four/raw/gemv131-q2-check.json.gz) anchor the 49 and 174 input IDs. Both answers use greedy generation for 64 tokens with natural stopping disabled. They can end mid-sentence. Prompt reuse is off, and each slot has 256 positions.

## Clocks and comparisons

Timing requires both model checks from the same build. The driver keeps three servers resident on Linux logical CPUs 0, 2 and 4. One server handles both requests at a time. The driver checks CPU activity on the two idle servers. Each server processes one untimed pair before six measured rounds in the order ABC, ACB, BCA, BAC, CAB, CBA. The questions swap slots on even rounds. Timed requests run without per-token traces and must reproduce the automatic check's answers.

Each pair produces 128 tokens. Each prompt evaluation produces its own first token. Of the 126 remaining decisions, at least 120 must run in pairs. Every simultaneous run must therefore show 60–63 two-input calls. The check derives this count by subtracting the server's decode-call increment from 128 and reconciles it with the graph trace during diagnostics.

* **Both first tokens** measures from simultaneous client release until each stream has returned at least one token.
* **Later first to later last** measures from the later first token to the later final token. Those events can belong to different streams.
* **Both complete** measures from simultaneous release until both streams close, including prompt processing. Combined tokens per second divides 128 by the median duration in seconds.
* **Individual request time** runs from that client's submission through the end of its stream.

Server startup, tokenization, model hashing and warm-up are outside these intervals. Hashing can warm the filesystem cache. Each ratio divides two durations from the same round. A ratio above one favors the denominator. The [collector](collect.py) reports the median ratio, total-duration ratio, win count and medians split by which setting ran first.

## Replay without weights

Run these commands from the repository root with Linux and Python 3.11 or newer. Keep the earlier studies in the checkout. Add `--complete` to require all three records. With the original Git history, `--history` also checks the screen sources, [360 parent files](parent.sha256) and both ways of reconstructing the [six edits](after.sha256).

~~~bash
set -euo pipefail
d=results/desktop/avx512/q4-decode/two/streams/serve
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_pairs.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on Linux

Use the [desktop prerequisites](../../../../../../../DESKTOP.md#linux-x86-64), GNU Binutils, llama.cpp b13171 at `.deps/llama.cpp`, the packaged `models/qwen2.5-1.5b/qwen2.5-1.5b-instruct-q4_k_m.gguf` and an idle AVX-512 VNNI host with the indicated CPUs. The native checks need an executable temporary directory. A different assembler can change the exact instruction bytes. Paths and tool versions can change program hashes, so keep a fresh launch manifest for each build.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/avx512/q4-decode/two/streams/serve"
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
python3 -BS "$d/build.py" --files "$d" --source "$s" >"$w/build.json"
cp "$d"/{parent,source,before,after}.sha256 "$w/"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
p="$w/launch.sha256"
cmd=(taskset -c 0,2,4 python3 -BuS "$d/pairs.py")
args=(--source "$s" --pins "$p")
for action in prepare preflight; do
    "${cmd[@]}" "$action" "${args[@]}" --server-sha "$server"
done
for phase in check avx2 time; do
    run="$w/dual213-$phase"
    action=$phase
    opts=()
    refs=()
    if [[ $phase == avx2 ]]; then action=check; opts=(--avx2); fi
    if [[ $phase == time ]]; then
        refs=(--proof "$w/dual213-check.json" --fallback "$w/dual213-avx2.json")
    fi
    "${cmd[@]}" "$action" "${args[@]}" "${opts[@]}" "${refs[@]}" --out "$run.json" >"$run.log" 2>&1
    python3 -BS "$d/pairs.py" audit --pins "$p" --out "$run.json" "${refs[@]}" | cmp - "$run.log"
done
~~~
