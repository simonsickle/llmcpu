# Combining a draft cache update with the next proposal

[Results](summary.md) · [Counts and paired samples](captures.json) · [Patch](release.patch.gz) · [Build](build.json) · [Native checks](native.log)

After a successful prediction, a small draft model still needs to process the token it predicted. The target has already checked that token and supplied one more. Usually the draft processes the first token immediately, then processes the second one at the next opportunity to make a prediction. The first pass computes vocabulary scores that nobody needs.

This experiment asks whether processing both tokens in one pass saves time. Only the second token needs to produce scores. The draft still proposes **one** new token, and the target checks it in the usual order. A rejected guess needs no extra draft update. We keep the [same five requests](../trace.py) and [proposal file](conversion.json) as the [one-token study](../README.md).

## Three settings

| ID | Name | Target | Draft cache update after acceptance |
| --- | --- | --- | --- |
| A | x4 | Direct | No draft |
| B | eager | Checks one proposal | Immediately |
| C | paired | Checks one proposal | With the next draft pass when possible |

All three settings request the [four-row kernel](../../../avx512/q4-decode/four/README.md) for eligible single-input Q4_K products using `LLMCPU_Q4_GEMV4=1`. Both draft settings also set `LLMCPU_Q4_TWO=split` for eligible [two-input products](../../../avx512/q4-decode/two/streams/serve/README.md). These process settings apply to both models. C alone sets `LLMCPU_SIMPLE_PAIR=1`. Comparing B and C isolates pairing. Comparing A and C includes the cost of running the draft model.

The [driver](draft.py) runs one mapped CPU server at a time, with three workers on Linux CPUs 0, 2 and 4, a 2,048-token context and a 512-token microbatch. The target is Qwen3 4B Instruct 2507 Q4_K_M. The draft is Qwen3 0.6B requantized from Q8_0 to Q4_K_M. Prompt caching, context shifts, checkpoints, GPU layers and server warm-up are disabled.

## When the draft can defer an update

The [patch generator](patch.py) changes the private llama.cpp b13171 build. Pairing requires a single uncached CPU sequence, compatible tokenizers, one proposal per pass and a finite greedy text completion. The draft and target must each have room for two rows. A full match can defer the update when another proposal and its bonus can still fit. A final match uses the ordinary update even if a single direct step remains. The code checks the previous token, bonus, position and draft cache extent before processing a pending row. Stopping or cancelling with a pending row clears both caches before the slot can be reused.

The [native probe](native.py) runs the integrated kernel checks and exercises the draft state transitions with [scripted verdicts](check.cpp). The probe covers all 64 six-verdict combinations followed by a mandatory miss, plus cancellation, reset, invalid prefixes and early stops. The [build verifier](build.py) checks the generated sources, release commands, dependencies and linked binaries. These checks complement the model runs, which use fixed output lengths and do not test cancellation.

## Answers and scores

Every fresh server answers five uncached requests at temperature zero with early stopping disabled. The [trace verifier](trace.py) requires the exact input tokens, outputs, text, stop reasons, proposal verdicts and draft cache events. In C the number of paired updates for each request equals the number of accepted proposals before its final proposal window. An update cannot carry over to the next request. The trace records each paired update separately.

| Request | Input tokens | Output tokens | Timing |
| --- | ---: | ---: | --- |
| City in France | 12 | 6 | Warm-up only |
| Database guide | 24 | 48 | Prose |
| Python function | 19 | 48 | Code |
| Repeated passage | 60 | 48 | Copy |
| City in France again | 12 | 6 | Reset check only |

The first diagnostic requires AVX-512 VNNI. The second sets `LLMCPU_AVX512=0` and `LLMCPU_VNNI=0` on the same host to verify AVX2 fallback. For each committed position the server hashes the full vector of 151,936 FP32 target scores. Within each CPU setting B and C must match the corresponding digest from A. This covers 23,702,016 scores per setting. The second target row after a rejection belongs to an unused branch and is counted separately. The draft settings must also agree on every acceptance and rejection. Differences across CPU settings are recorded separately. Fixed-length continuations may end mid-answer, so agreement does not measure answer quality.

## Timing rule fixed in advance

Six rounds use every launch order once, `ABC BCA CAB CBA ACB BAC`. The timed launches keep the token and decision traces and omit score logging. They must reproduce the AVX-512 diagnostic's answers and draft verdicts. Within each round we sum the three measured requests' first-token delays, first-to-last intervals and full request durations separately. First-to-last time covers 141 continuation tokens including any last unpaired steps. Full request time includes prompt processing and stream closure for 144 tokens. Tokenization, startup, warm-up and reset are outside these intervals.

A ratio divides the left duration by the right duration in the same round. C must execute at least one paired update across the three measured requests in each round. It qualifies only if **both** A/C and B/C also meet all the following conditions.

- The median first-to-last ratio exceeds 1.03× and C is strictly faster in at least five of six rounds.
- Both order-specific median ratios and the ratio of summed first-to-last durations exceed 1.00×.
- Each individual request's median first-to-last ratio reaches 0.98×.
- The median full request ratio reaches 1.00×.

The [collector](collect.py) uses exact nanosecond fractions before rounding for display. It reports every pair and retains measurements even if C misses the rule. Results on a single CPU and three prompts give limited guidance for other workloads.

Following [STBLarge §4.4](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf), we also measure time per confirmed token. For `N` one-token proposal windows with `K` accepted guesses, the windows commit `N + K` tokens. We divide the sum of the draft and verification timers by that count. Pairing moves work from one verification to the next draft pass. Adding both timers captures that shift. The timers exclude the prompt and any final direct step.

## Replay offline

From the repository root, use Python 3.11 or newer. The [previous collector](../collect.py) supplies the one-token score accounting, interval calculations and append-only writer. Keep the earlier results in place. Replay needs no model or executable.

~~~bash
set -euo pipefail
d=results/desktop/draft-model/two/paired
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_trace.py" -v
python3 -BS "$d/test_draft.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

Add `--complete` to require both diagnostics and timing. In a Git checkout add `--history` to reconstruct the candidate from the recorded parent using both the saved patch and the generator. The completed archive also supports a byte-for-byte timing transcript check.

~~~bash
python3 -BS "$d/draft.py" audit --pins "$d/launch.sha256" --out "$d/raw/pair242-time.json.gz" \
    --proof "$d/raw/pair242-check.json.gz" --fallback "$d/raw/pair242-avx2.json.gz" |
    cmp - <(gzip -dc "$d/raw/pair242-time.log.gz")
~~~

## Repeat on Linux

Follow the [desktop setup](../../../../../DESKTOP.md#linux-x86-64) with llama.cpp b13171 in `.deps/llama.cpp` and both models under `models`. Use the required CPU features and logical CPU IDs. Choose a temporary directory with execution enabled and space to build and requantize. Rebuilding can change executable hashes. The example makes a fresh manifest and keeps the original reports intact.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/draft-model/two/paired"
w=$(mktemp -d)
s="$w/src"
mkdir -p "$s/.deps"
git archive "$(cat "$d/base.txt")" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/.deps/llama.cpp" "$s/.deps/llama.cpp"
ln -s "$PWD/models" "$s/models"
(cd "$s" && sha256sum --quiet -c "$d/parent.sha256")
gzip -dc "$d/release.patch.gz" | git -C "$s" apply --no-index --whitespace=error-all -
(cd "$s" && sha256sum --quiet -c "$d/source.sha256")
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ninja -C "$s/build/linux" -j3 check-kquants llama-server fit-screen llama-quantize
python3 -BS "$d/native.py" --source "$s" | cmp - "$d/native.log"

proposal="$w/qwen3-proposal.gguf"
"$s/build/linux/bin/llama-quantize" --allow-requantize \
    "$s/models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf" "$proposal" Q4_K_M 3
test "$(stat -c %s "$proposal")" = 396704416
printf '%s  %s\n' 15e434d8ddf0af38fe3f7003af6ce6eac4edada6df34324aa45979f9cc79f02e "$proposal" | sha256sum -c -

cp "$d"/{parent,source,after}.sha256 "$w/"
p="$w/launch.sha256"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
cmd=(taskset -c 0,2,4 python3 -BuS "$d/draft.py")
args=(--source "$s" --pins "$p" --draft-model "$proposal")
for action in prepare preflight; do
    "${cmd[@]}" "$action" "${args[@]}" --server-sha "$server"
done
python3 -BS "$d/build.py" --source "$s" --pins "$p" >"$w/build.json"
for phase in check avx2 time; do
    action=check
    extra=()
    refs=()
    if [[ $phase == avx2 ]]; then extra=(--avx2); fi
    if [[ $phase == time ]]; then
        action=time
        refs=(--proof "$w/pair242-check.json" --fallback "$w/pair242-avx2.json")
    fi
    run="$w/pair242-$phase"
    "${cmd[@]}" "$action" "${args[@]}" "${extra[@]}" "${refs[@]}" --out "$run.json" >"$run.log" 2>&1
    python3 -BS "$d/draft.py" audit --pins "$p" --out "$run.json" "${refs[@]}" | cmp - "$run.log"
done
~~~
