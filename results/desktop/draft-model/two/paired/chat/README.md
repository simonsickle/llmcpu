# Does combining draft updates help on new Qwen3 chats?

[Results](summary.md) · [Answers and format checks](summary.md#responses-and-format-checks) · [Paired measurements](captures.json) · [Launch inputs](launch.sha256)

The [first trial](../summary.md) tested three fixed-length continuations. Combining a draft cache update with the next prediction yielded a median paired speedup of 1.1113× over immediate updates. Yet the combined version won only four of six rounds. When it ran first, its median ratio was 0.9961×. The [original rule](../README.md#timing-rule-fixed-in-advance) required at least five wins and a ratio above one in both launch orders.

This follow-up keeps the [same server build](../build.json), uses four new questions and lets the model stop naturally. It asks specifically whether combining updates helps a user who already runs a small draft model. Its decision rule was set for these new chats before the score checks. The new timings are reported separately.

## What the CPU runs

| Setting | Driver name | Target | How the small model handles an accepted token |
| --- | --- | --- | --- |
| A | `x4` | Direct generation | No small model |
| B | `eager` | Checks one proposal | Processes the token immediately |
| C | `paired` | Checks one proposal | Processes the token with the next input when possible |

On a match, the target can return its next token too. The draft then has two tokens to read. In C the draft can read both in one pass and request scores only for the second. The proposal limit remains one. At the end of an answer there may be no next prediction to combine with a pending update. The [cache logic and native checks](../README.md#when-the-draft-can-defer-an-update) cover the conditions for deferring work and clearing pending state.

All three settings select [four-row Q4_K products](../../../../avx512/q4-decode/four/README.md) with `LLMCPU_Q4_GEMV4=1`. B and C also use `LLMCPU_Q4_TWO=split` for [two-input products](../../../../avx512/q4-decode/two/streams/serve/README.md). C alone sets `LLMCPU_SIMPLE_PAIR=1`. Comparing B with C isolates the cache change. Comparing A with C also includes the cost of running the smaller model.

The [driver](draft.py) runs the mapped Qwen3 4B Instruct 2507 Q4_K_M target on Linux CPUs 0, 2 and 4. The [draft](conversion.json) is Qwen3 0.6B requantized from Q8_0 to Q4_K_M. Both models use three workers. Each fresh server has one slot, a 2,048-token context and a 512-token microbatch limit. It runs the CPU build of llama.cpp b13171 without GPU layers, context shifts, prompt reuse or checkpoints.

## New inputs and natural stops

Each launch starts and ends with the same arithmetic question. Both requests must return `4` and the end token within 16 tokens. They check that state left by the four intervening requests cannot change the repeated answer. The [exact chat messages](trace.py) use the model's chat template, greedy decoding and a maximum of 96 generated tokens per measured request.

| Chat | Task | Observable property of the direct answer |
| --- | --- | --- |
| Advice | Explain to a beginner why bread dough rests | Word and punctuation-ending counts |
| Python | Write `longest_word` with first-match tie breaking and an empty-list case | Python syntax and a single one-argument function of that name |
| Records | Map six station codes to elevations in a JSON object | Unique keys with the six exact numeric values |
| Translation | Translate a workshop memo into Spanish | Both times and the room number appear once each with no extra numbers |

The [answer checks](quality.py) keep the text, output length and stop condition. A limit stop can leave an unfinished answer. The Python check parses the reply without running it. Punctuation counts do not establish sentence boundaries, and checks of form cannot establish correctness of advice, behavior of code or translation quality. These observations have no effect on the timing decision.

## How to read the score checks

The first diagnostic runs with AVX-512 VNNI. The second forces `LLMCPU_AVX512=0` and `LLMCPU_VNNI=0` on the same machine. For each CPU setting, B and C must match A's input IDs, delivered token IDs, answer text, stop condition and digest of all 151,936 target FP32 scores at every delivered position. B and C must also agree on which guesses were accepted. The collector compares the two CPU settings separately.

When a guess is wrong the second target row belongs to an unused branch. When both models select the end token, the sampler can supply an [undelivered bonus](../../../early-stop/README.md). The trace counts unused rows separately. In `N` proposal windows with `K` matches and `U` undelivered bonuses, the windows deliver `N + K − U` tokens. The first prediction from the prompt and any final direct step fall outside these windows. Following [STBLarge §4.4](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf), we count the cost of both proposing and verifying when measuring the time per confirmed token. Pairing can move work between the two timers.

## Timing rule for these four chats

Both diagnostics must pass before timing. The driver keeps the delivery and proposal traces and turns off score logging. Each timed launch must reproduce the AVX-512 check's answers and decisions. The six launch orders `ABC BCA CAB CBA ACB BAC` run twice, giving 12 rounds and 36 fresh servers. Each setting runs first, second and third four times each. Within a round, all three servers get the four chats in the same order. Round one uses the table order. Each later round moves the first chat to the end. Each chat starts three rounds.

The client records time from submission to the first token, time between first and last delivered tokens, and complete time from submission through stream closure. Complete time includes prompt processing. The clocks exclude template rendering, tokenization, model startup and the two arithmetic requests. Within a round, sum each interval over the four chats before dividing two settings' totals. A ratio above one favors the denominator. For example, B/C above one means C took less time than B.

The [collector](collect.py) uses exact nanosecond ratios before rounding for display. C must use pairing during the measured chats in every round. All of the following must also hold.

- The median B/C first-to-last ratio exceeds 1.03×. C wins at least 9 of 12 rounds on this interval. A tie earns no win.
- For that interval both order-specific medians exceed 1.00× and the ratio of summed B times to summed C times exceeds 1.01×.
- Each of the four chats has a median B/C first-to-last ratio of at least 0.97×.
- The median B/C ratio for complete requests reaches 1.00×. The corresponding A/C ratio reaches 0.98×.

The A/C condition allows a small loss against direct decoding. Passing this follow-up alone cannot establish a gain against direct decoding, other models or GPUs. Repeated runs measure timing variation on this machine. They still cover only four new questions.

## Replay offline

Use Python 3.11 or newer and Bash from the repository root. Keep the [original paired trial](../README.md) and its dependencies in place. The [361 product files](source.sha256), server digest and proposal weights match that trial. Replay needs no model or executable.

~~~bash
set -euo pipefail
d=results/desktop/draft-model/two/paired/chat
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_trace.py" -v
python3 -BS "$d/test_quality.py" -v
python3 -BS "$d/test_draft.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
python3 -BS "$d/quality.py" "$d/raw/follow260-check.json.gz"
~~~

Add `--history` in a Git checkout to reconstruct the original product from the recorded parent and patch. The completed archive supports the following checks of all three phases and the exact timing transcript.

~~~bash
set -euo pipefail
d=results/desktop/draft-model/two/paired/chat
python3 -BS "$d/collect.py" --complete
python3 -BS "$d/draft.py" audit --pins "$d/launch.sha256" --out "$d/raw/follow260-time.json.gz" \
    --proof "$d/raw/follow260-check.json.gz" --fallback "$d/raw/follow260-avx2.json.gz" |
    cmp - <(gzip -dc "$d/raw/follow260-time.log.gz")
python3 -BS - "$d/captures.json" <<'PY'
import json, sys
from pathlib import Path
timing = json.loads(Path(sys.argv[1]).read_bytes())["captures"]["time"]["timings"]
print("Meets rule", timing["qualifies"], timing["checks"])
for task in ("total", "advice", "python", "records", "translation"):
    result = timing["tasks"][task]
    ratio = result["metrics"]["decode_ns"]["comparisons"]["eager/paired"]
    print(task, "B/C", round(ratio["paired"], 4), "C wins", ratio["wins"], "of 12")
PY
~~~

## Repeat on Linux

Follow the [desktop prerequisites](../../../../../../DESKTOP.md#linux-x86-64). Use the pinned b13171 sources in `.deps/llama.cpp`, the original Qwen3 model files under `models`, a temporary directory with execution enabled and a quiet AVX-512 VNNI host with logical CPUs 0, 2 and 4 available. The [experimental patch](../release.patch.gz) applies to its recorded parent. Keep the new measurements separate. A new build can produce a different executable digest, so the driver creates a fresh launch manifest. The archived comparison requires the original server digest.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/draft-model/two/paired/chat"
paired="$d/.."
w=$(mktemp -d)
s="$w/src"
mkdir -p "$s/.deps"
git archive "$(cat "$paired/base.txt")" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/.deps/llama.cpp" "$s/.deps/llama.cpp"
ln -s "$PWD/models" "$s/models"
(cd "$s" && sha256sum --quiet -c "$paired/parent.sha256")
gzip -dc "$paired/release.patch.gz" | git -C "$s" apply --no-index --whitespace=error-all -
(cd "$s" && sha256sum --quiet -c "$d/source.sha256")
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ninja -C "$s/build/linux" -j3 check-kquants llama-server fit-screen llama-quantize
python3 -BS "$paired/native.py" --source "$s" | cmp - "$paired/native.log"

proposal="$w/qwen3-proposal.gguf"
"$s/build/linux/bin/llama-quantize" --allow-requantize \
    "$s/models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf" "$proposal" Q4_K_M 3
test "$(stat -c %s "$proposal")" = 396704416
printf '%s  %s\n' 15e434d8ddf0af38fe3f7003af6ce6eac4edada6df34324aa45979f9cc79f02e "$proposal" | sha256sum -c -

cp "$d/source.sha256" "$w/"
p="$w/launch.sha256"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
cmd=(taskset -c 0,2,4 python3 -BuS "$d/draft.py")
args=(--source "$s" --pins "$p" --draft-model "$proposal")
for action in prepare preflight; do
    "${cmd[@]}" "$action" "${args[@]}" --server-sha "$server"
done
python3 -BS "$paired/build.py" --source "$s" --pins "$p" >"$w/build.json"
for phase in check avx2 time; do
    action=check
    extra=()
    refs=()
    if [[ $phase == avx2 ]]; then extra=(--avx2); fi
    if [[ $phase == time ]]; then
        action=time
        refs=(--proof "$w/follow260-check.json" --fallback "$w/follow260-avx2.json")
    fi
    run="$w/follow260-$phase"
    "${cmd[@]}" "$action" "${args[@]}" "${extra[@]}" "${refs[@]}" --out "$run.json" >"$run.log" 2>&1
    python3 -BS "$d/draft.py" audit --pins "$p" --out "$run.json" "${refs[@]}" | cmp - "$run.log"
done
python3 -BS "$d/quality.py" "$w/follow260-check.json"
printf 'Repeat records in %s\n' "$w"
~~~
