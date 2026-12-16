# Sharing Q4_K weights between two CPU requests

[Model results](summary.md) · [Measurements](captures.json) · [Patch](release.patch.gz) · [Build](build.json)

Two people asking different questions can use the same weights. This experiment asks whether three CPU workers can finish both answers sooner by unpacking each Q4_K block once for several inputs. It uses Qwen2.5 1.5B Instruct Q4_K_M with mapped weights and two independent contexts. The [earlier AVX2 experiment](../../q4-pairs/README.md) shared one input across weight rows. Here the worker shares one weight row across inputs.

## What changes

**A** runs the existing kernels. **B** sets `LLMCPU_Q4_RAW_BATCH=1` in the same executable. The [patch generator](patch.py) adds a 256-bit path for two to eight inputs. It reuses the header, scales and four-bit weights of a 144-byte block. Each input keeps its own product and minimum accumulators. AVX2 uses integer multiply-add and addition. The VNNI path can use a dot product to accumulate pairs of signed words.

The existing 144 KiB worker buffer holds 512 prepared activation blocks of 288 bytes each. For a width of *k* blocks, a tile fits at most four inputs and at most ⌊512 / *k*⌋. The worker distributes inputs across tiles and sends any final single input through the existing strip loop. Eligible work requires at least eight output rows and between 1 and 256 blocks of 256 columns. Padded weight strides are supported. The dispatcher checks all outputs for overlap with other outputs, inputs, weights and descriptors before writing any result. The experiment leaves the 512-bit path alone.

| Model check | Timing | CPU controls | Expected grouped marker on B |
| --- | --- | --- | --- |
| `check` | `time` | `LLMCPU_AVX512=0`, `LLMCPU_VNNI=0` | `llmcpu Q4_K raw rows AVX2` |
| `vl` | `vltime` | `LLMCPU_AVX512=256` | `llmcpu Q4_K raw rows AVX-VNNI` |
| `wide` | None | Automatic AVX-512 VNNI | Absent |

These are dispatch settings on a host capable of AVX-512. A machine with only AVX2 may give different results. The VNNI label describes the operation. A separate `llmcpu VNNI encoding AVX-512VL` message identifies use of that encoding. A grouped marker establishes first use, which can include a prompt tail. It cannot establish how many matrix products ran through that path.

## Checks and workload

The [build verifier](build.py) checks the release settings, generated files, compiler commands and dependencies. The [ELF verifier](identity.py) checks ten functions, including the 256-bit VNNI entry points and their branches to AVX-512VL. It compares instruction bytes and referenced tables in the two assembly objects, `check-kquants` and `llama-server`. The [native checks](native.py) use [guard pages and linker wrappers](check.cpp) to test the activation layout, rounding modes, refusals, dense and routed GGML products, and a dispatcher compiled for AVX2 only. The [transcript](native.log) records coverage.

The [driver](pairs.py) uses a CPU cache question and a library newsletter prompt ending after Tuesday. The [earlier token records](../../../avx512/q4-decode/four/raw/gemv131-q2-check.json.gz) anchor the 49 and 174 input IDs. Each context has 256 positions. Each request generates 64 greedy tokens without prompt reuse or early stopping. Answers can end mid-sentence.

Within each CPU setting, a one-slot reference answers both questions in sequence. The two concurrent settings must match those prompt IDs, generated IDs, text and stops. At each delivered token, the SHA-256 digest of all 151,936 FP32 vocabulary scores must agree. This covers 19,447,808 scores per setting. The [collector](collect.py) reconciles trace positions with slot ownership and independently checks the answer and score sequences. The summary also compares the serial traces across CPU settings. This comparison is descriptive.

The two prompt evaluations each emit a first token. Of the remaining 126 decisions, at least 120 must run in pairs. Each paired step saves one target call, so 128 minus the server’s increase in calls must give 60 to 63 two-input calls. Diagnostic traces must confirm this count.

## Timing

Both timing series require all three checks. Each runs two resident servers on Linux logical CPUs 0, 2 and 4. One server handles both requests while the other stays idle. Each processes one warm-up pair. Then eight measured rounds run in the order AB, BA, BA, AB, AB, BA, BA, AB. The questions swap slots in even rounds. The driver checks the idle process’s CPU ticks and verifies every timed answer against its own CPU path. Per-token score logging is off.

* **Both complete** runs from the clients’ simultaneous release until both streams close. This includes prompt processing. Combined throughput divides 128 tokens by the median duration in seconds.
* **Both first tokens** ends when both clients have seen a token.
* **Later first to later last** measures from the later first token to the later final token. These events may belong to different streams.
* **Individual request time** runs from that client’s submission through stream closure.

Server startup, model hashing, tokenization and warm-up are outside these intervals. Hashing may warm the file cache. Compare A and B within each series. Ratios above one favor B. The table reports median paired ratios, wins, medians by order and the ratio of total durations.

## Replay without a model

Use Linux and Python 3.11 or newer from the repository root. The prior studies supply hash-checked helpers. Add `--complete` to require all five records. With the original Git history, `--history` checks the [360 parent files](parent.sha256) and regenerates the [seven edits](after.sha256) using both the patch and its generator.

~~~bash
set -euo pipefail
d=results/desktop/avx2/q4-shared/two
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_pairs.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on Linux

Use the [desktop prerequisites](../../../../../DESKTOP.md#linux-x86-64), GNU Binutils, llama.cpp b13171 at `.deps/llama.cpp`, the packaged `models/qwen2.5-1.5b/qwen2.5-1.5b-instruct-q4_k_m.gguf` and an idle AVX-512 VNNI host with the indicated CPUs. The native checks need an executable temporary directory. Assembler and tool versions affect the instruction and program hashes. Each new build needs its own launch manifest.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/avx2/q4-shared/two"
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
for phase in check vl wide time vltime; do
    run="$w/narrow219-$phase"
    refs=()
    if [[ $phase == *time ]]; then
        refs=(--proof "$w/narrow219-check.json" --fallback "$w/narrow219-vl.json" --wide "$w/narrow219-wide.json")
    fi
    "${cmd[@]}" "$phase" "${args[@]}" "${refs[@]}" --out "$run.json" >"$run.log" 2>&1
    python3 -BS "$d/pairs.py" audit --pins "$p" --out "$run.json" "${refs[@]}" | cmp - "$run.log"
done
~~~
