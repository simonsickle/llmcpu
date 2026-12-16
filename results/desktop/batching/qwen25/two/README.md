# Two independent Qwen2.5 prompts on three CPU workers

[Command results](summary.md) · [All paired measurements](captures.json) · [Workloads](cases.py) · [Patch](release.patch.gz)

When two requests decode together, the CPU can reuse each batch of weights for both requests. This study asks how much that helps over the lifetime of a command, including starting Python and the model server, reading the prompts, returning ordered JSON Lines and shutting down.

## Try the measured configuration

Use a build with the [launcher change](patch.py), the [desktop prerequisites](../../../../../DESKTOP.md#linux-x86-64) and Qwen2.5 1.5B Instruct Q4_K_M. From the repository root, this example sends the two longer requests on standard input.

~~~bash
d=results/desktop/batching/qwen25/two
python3 -BS "$d/cases.py" balanced |
    python3 -BS scripts/batch_prompts.py qwen2.5-1.5b --slots 2 --ctx 256 \
        --weights mapped --threads 3 --mask 0x15 --steps 64 --tuned-ops
~~~

Use `mixed` for the shorter queue. The mask selects logical CPUs 0, 2 and 4. Adjust it for the host when trying the example. Omit `--tuned-ops` for the regular two-slot command. For a serial run, also change `--slots 2` to `--slots 1`.

The tuned command reports actual use on standard error. For example, `qwen2.5-1.5b Two-input Q4_K ran on AVX-512 VNNI.` requires both a grouped generation step and a matching kernel marker. A short or isolated request can finish without overlap. In that case the command can report `Two-input Q4_K was not observed.` The markers cover the process, so they cannot count how many individual projections used the kernel.

## Why these settings

The [earlier selection rule](../../../avx512.md#which-settings-merit-a-client-test) used simultaneous requests on resident servers. The [collector](collect.py) replays the original clocks for each instruction path. It checks completion time, time between the later first and last tokens, win counts and order effects before accepting the two selected implementations.

* The [AVX-512 VNNI comparison](../../../avx512/q4-decode/two/streams/serve/summary.md) favored splitting the output strip into four streams of weights. The extra prefetch variant won two of six completion pairs against this loop.
* On [AVX2 and 256-bit VNNI](../../../avx2/q4-shared/two/summary.md), sharing the unpacked scales and four-bit weights between inputs improved completion time in seven of eight pairs for each setting.

The new client sets `LLMCPU_Q4_TWO=split` and `LLMCPU_Q4_RAW_BATCH=1` together after clearing inherited operator settings. The CPU dispatcher selects the applicable implementation. This [three-file change](after.sha256) affects the launcher, the queue client and their tests. It uses the two kernel families already in the [parent revision](base.txt).

| Check | Timing | CPU configuration | Expected tuned status |
| --- | --- | --- | --- |
| `check` | `time` | Automatic on this host | AVX-512 VNNI |
| `avx2` | `a2time` | `LLMCPU_AVX512=0` and `LLMCPU_VNNI=0` | AVX2 |
| `vl` | `vltime` | `LLMCPU_AVX512=256` | AVX-VNNI |

All three settings run on the same Linux host. The last status identifies the 256-bit operation. The server reports AVX-512VL encoding separately when used. These measurements cover one CPU, one model and three workers. A machine limited to AVX2 can have different memory bandwidth and execution costs.

## Inputs and accuracy

The [workload builder](cases.py) recovers two queues from hash-checked records. Every request uses the chat template, greedy generation, natural stopping and its own prompt. The client writes answers in input order, even when a later answer finishes sooner.

| Queue | Requests | Input tokens | Output tokens | EOS | Vocabulary values checked per setting |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced | 2 | 223 | 128 | 0 | 19,447,808 |
| Mixed | 8 | 323 | 48 | 4 | 7,292,928 |

The [balanced prompts](../../../avx512/q4-decode/two/streams/serve/README.md) ask about CPU caches and a library newsletter. The earlier server test suppressed EOS. Here both answers must reach the same 64-token caps naturally. The [mixed queue](../raw/batch46-natural-mapped-q25.json) includes short answers and longer continuations, with budgets of 32, 11, 32, 13, 32, 8, 32 and 7 tokens. Output counts include sampled EOS tokens. Capped text can stop mid-sentence.

Each diagnostic runs the [batch client](../../../../../scripts/batch_prompts.py) in a fresh interpreter. The [driver](serve.py) first checks the actual launch arguments and environment, then adds server counters, token ID logging and score hashes. It requests token IDs in the HTTP response. Every two-slot result must match the current one-slot control on the same CPU path, including the input and output IDs, every output byte and all 151,936 pre-sampling FP32 scores per token by SHA-256. This checks numerical and behavioral agreement. It does not grade answer quality.

The collector reconstructs slot ownership and sampled IDs from graph traces. Balanced requests must share at least 60 of the 63 steps after the first token. Mixed requests must have at least one shared step. Both counts must agree with the server counters. Any difference between the current serial controls and older records appears separately in the [summary](summary.md).

The [build verifier](build.py) checks compiler settings, dependencies and the linked instructions and constant tables of both kernel families. The [native controls](native.py) test the switches together, separately and with disabled or invalid settings. Their [transcript](native.log) covers 720 GGML graph comparisons against stock.

## Command clocks

Each timing series requires all three diagnostics. A round runs A, B and C on each queue. The six orders are ABC, ACB, BCA, BAC, CAB and CBA. The balanced queue comes first on odd rounds, the mixed queue first on even rounds. Each series launches 36 fresh commands without diagnostic probes. Timed commands must repeat the matching serial output bytes and the expected standard error.

The parent process prepares stdin before starting the clock. Each interval begins immediately before launching the command. It records when it reads the first and last complete output lines, then when the process exits. Lines in one read share a timestamp. These are complete responses in input order. A longer first response can delay the second line. Server startup, prompt preparation, generation, output and shutdown all affect total duration. Hashing the model happens before the series and can warm the operating system’s file cache.

Compare the regular two-slot and tuned two-slot times to isolate tuning. Comparing the tuned command with one slot also includes the effect of concurrency. The [measurements](captures.json) include all three comparisons, medians split by order, individual ratios, wins and ratios of total durations. Ties count as zero wins.

## Replay without weights

Run from the repository root with Linux and Python 3.11 or newer. Keep the two earlier Q4_K studies in the checkout. Add `--complete` to require all six captures. With Git history available, add `--history` to check all [360 original files](parent.sha256) and reproduce the three edits from the source patch and the generator independently.

~~~bash
set -euo pipefail
d=results/desktop/batching/qwen25/two
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_cases.py"
python3 -BS "$d/test_serve.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat the trial on Linux

Use the packaged `models/qwen2.5-1.5b/qwen2.5-1.5b-instruct-q4_k_m.gguf`, llama.cpp b13171 at `.deps/llama.cpp`, GNU Binutils and an idle AVX-512 VNNI machine with the indicated CPUs. Keep the source and assembly tools consistent with the [build receipt](build.json). Different assemblers can change the instruction hashes. A separate launch manifest binds each new build to its own server.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/qwen25/two"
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
cmd=(taskset -c 0,2,4 python3 -BuS "$d/serve.py")
args=(--source "$s" --pins "$p")
for action in prepare preflight; do
    "${cmd[@]}" "$action" "${args[@]}" --server-sha "$server"
done
for phase in check avx2 vl time a2time vltime; do
    run="$w/serve230-$phase"
    refs=()
    if [[ $phase == *time ]]; then
        refs=(--proof "$w/serve230-check.json" --fallback "$w/serve230-avx2.json" --vl "$w/serve230-vl.json")
    fi
    "${cmd[@]}" "$phase" "${args[@]}" "${refs[@]}" --out "$run.json" >"$run.log" 2>&1
    python3 -BS "$d/serve.py" audit --pins "$p" --out "$run.json" "${refs[@]}" | cmp - "$run.log"
done
~~~
