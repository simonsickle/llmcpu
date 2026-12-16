# One or three draft tokens on Qwen3 4B

[Results](summary.md) · [Per-round measurements](captures.json) · [Launch inputs](launch.sha256) · [Server build](../../../avx512/q4-decode/four-inputs/serve/build.json)

Can a CPU finish a chat sooner by having Qwen3 0.6B propose three tokens at a time? On a full match, Qwen3 4B can return all three and one more token in a single pass. A miss on the first guess wastes the work of proposing the next two. Following the expected-progress idea in [STBLarge §4.4](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf), this experiment measures elapsed time per delivered token with two fixed proposal limits.

## What changes

The server checks rollback support with two tokens before processing a request. In a [separate startup check](startup.py) we launched each setting on both CPU paths and sent no prompts. [Those eight launches](startup.log) already recorded the two-input split on AVX-512 in B, C and D. None recorded the four-input split. Verified batch events establish how many guesses the target checked during each chat. A startup message alone cannot establish that.

The first diagnostic stopped at C because the checker expected a two-input marker only for a two-position verification. We tested the startup behavior, corrected the checker and repeated the diagnostic from A. The comparison uses the complete rerun and the original server.

All settings request [four weight rows at a time](../../../avx512/q4-decode/four/README.md) with `LLMCPU_Q4_GEMV4=1` for a single input. A full verification step has one input for the previous token and one per guess. That gives the CPU a chance to share a weight block across two or four inputs from a **single chat**.

| ID | Driver setting | Guess limit | Two inputs | Four inputs |
| --- | --- | ---: | --- | --- |
| A | `direct` | 0 | Ordinary | Ordinary |
| B | `one` | 1 | Split | Ordinary |
| C | `three` | 3 | Split | Ordinary |
| D | `quad` | 3 | Split | Split |

B, C and D request the [two-input kernel](../../../avx512/q4-decode/two/streams/serve/README.md) with `LLMCPU_Q4_TWO=split`. D also requests the [four-input kernel](../../../avx512/q4-decode/four-inputs/serve/README.md) with `LLMCPU_Q4_FOUR=1`. Both switches apply to eligible mapped Q4_K projections in either model. Each first-use message confirms that the kernel ran at least once. The [trace](trace.py) counts verification steps separately. C and D must each check four positions together at least once per measured chat. Near the output limit they can check a shorter window to leave room for the target’s own prediction.

- **B/C** tests increasing the proposal limit while keeping the same kernel switches.
- **C/D** isolates the four-input switch.
- **B/D** compares the two limits with a specialized kernel available at each full width.
- **A/D** compares direct generation with the full cost of drafting and checking up to three guesses.

To try D on Linux, rebuild the bundled server and [prepare the draft file](../../../../../DESKTOP.md#use-a-smaller-local-model-for-proposals). For B, omit `LLMCPU_Q4_FOUR` and change `--draft-tokens` to `1`.

~~~sh
LLMCPU_Q4_GEMV4=1 LLMCPU_Q4_TWO=split LLMCPU_Q4_FOUR=1 \
    python3 scripts/local.py qwen3-4b "Why do bread recipes ask you to let the dough rest?" \
    --draft-model models/qwen3-0.6b/draft-Q4_K_M.gguf --draft-tokens 3 \
    --weights mapped --threads 3 --ctx 2048 --steps 96
~~~

## What must match

The [driver](draft.py) uses one mapped Qwen3 4B Instruct 2507 Q4_K_M target, one slot, a 2,048-token context and a 512-token microbatch limit. The [draft](conversion.json) is Qwen3 0.6B converted from Q8_0 to Q4_K_M. Both models run on the same three Linux workers on logical CPUs 0, 2 and 4. Each request uses greedy sampling, a fresh prompt and natural end-of-generation (EOG) handling. Server warm-up, checkpoints, context shifts and GPU layers are off.

The [four messages](../paired/chat/trace.py) ask for bread-making advice, a Python function, a JSON object with six station elevations and a Spanish translation. Each has a 96-token output limit. The same arithmetic question opens and closes every launch. Both replies must give `4` and the end token within 16 tokens. The repeat checks for stale state after the other four answers.

The first diagnostic uses AVX-512 VNNI. A second forces `LLMCPU_AVX512=0` and `LLMCPU_VNNI=0` on the same host. Within each CPU mode, B, C and D must match A on every input ID, delivered token ID, answer, stop condition and digest of all 151,936 target FP32 scores at each delivered position. C and D must also match each proposal decision. Rejected continuations and unused bonuses are recorded separately.

The [history check](history.py) compares A and B against the corresponding direct and one-guess results in the [earlier chats](../paired/chat/summary.md), including delivered scores and proposal decisions. It also repeats the [format checks](../paired/chat/quality.py), including Python syntax without running the generated function. An answer can match the target exactly and still be wrong or cut short.

**Count delivered tokens.** Across an answer, add the number of target calls and the server's count of accepted proposals, then subtract undelivered bonuses. When both models choose EOG before the final proposal, the server counts EOG as its final target decision. When they match on the final proposal and it is EOG, the sampler can produce a [bonus that the server never sends](../../early-stop/README.md). This distinction matters when comparing calls saved at different proposal limits.

For the cost per confirmed token, count only passes that checked guesses. Add their draft and verification times, then divide by the number of tokens those passes delivered. The first prediction and any final direct step fall outside that calculation. The client’s generation interval also includes the final step.

## How to read the timings

Both diagnostics must pass before timing. Each timed run must reproduce its AVX-512 answers and decisions with the score digests disabled. The eight rounds use launch orders `ABDC BCAD CDBA DACB DACB CDBA BCAD ABDC`. Each setting occupies each position twice and precedes each other setting in four rounds. Each round starts four fresh servers in sequence. They all use the same question order within that round. The first measured question rotates by one each round.

The client measures the wait from submission to the first token, generation from first to last token, and the whole request through stream closure. Completion includes prompt processing. The clocks exclude server startup, template rendering, tokenization and both arithmetic requests. Opening and hashing the models can warm the file cache. A fresh command can pay additional startup time to load the draft.

For each interval, sum the four chats within each launch before dividing times within each round. A ratio above one favors the setting on the right. The [collector](collect.py) applies the following rule separately to B/D, C/D and A/D before rounding.

- The median paired generation ratio must exceed 1.03×. D must win at least six of eight rounds. Ties earn no wins.
- The generation median must exceed 1.00× in each launch order. Dividing the sum of generation times across rounds by the corresponding sum for D must give more than 1.01×.
- Each individual chat must have a median paired generation ratio of at least 0.95×.
- The median paired complete-request ratio must reach 1.00×.

D must clear all three comparisons to qualify for further testing as a preset. The archive retains results regardless of that decision. These are repeated measurements of four existing questions on one CPU host. They provide no GPU timing or estimate for arbitrary chats.

## Replay offline

Run from the repository root with Bash and Python 3.11 or newer. Keep the [four-input server evidence](../../../avx512/q4-decode/four-inputs/serve/README.md), [earlier chats](../paired/chat/README.md) and their dependencies in place. The archive uses the same [360 product files](source.sha256) and server as that four-input study. Offline replay needs no executable or model files.

~~~bash
set -euo pipefail
d=results/desktop/draft-model/two/widths
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_trace.py" -v
python3 -BS "$d/test_history.py" -v
python3 -BS "$d/test_draft.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
python3 -BS "$d/history.py" "$d/raw/width271-check.json.gz"
~~~

Add `--history` in a Git checkout to verify the recorded server sources against the original commit and patch. Once all three phases are available, check completeness and compare the timing transcript byte for byte.

~~~bash
set -euo pipefail
d=results/desktop/draft-model/two/widths
python3 -BS "$d/collect.py" --complete
python3 -BS "$d/draft.py" audit --pins "$d/launch.sha256" --out "$d/raw/width271-time.json.gz" \
    --proof "$d/raw/width271-check.json.gz" --fallback "$d/raw/width271-avx2.json.gz" |
    cmp - <(gzip -dc "$d/raw/width271-time.log.gz")
~~~

## Repeat on Linux

Follow the [desktop prerequisites](../../../../../DESKTOP.md#linux-x86-64). Use the pinned llama.cpp b13171 checkout in `.deps/llama.cpp`, the original `qwen3-4b` and `qwen3-0.6b` downloads in `models`, GNU Binutils, a temporary directory with execution enabled and an idle AVX-512 VNNI machine with the specified CPUs. Match the [build tools](../../../avx512/q4-decode/four-inputs/serve/build.json) for the assembly checks. A local rebuild can have a different server digest. The commands write a fresh launch manifest and measurements in a separate directory.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/draft-model/two/widths"
four="$PWD/results/desktop/avx512/q4-decode/four-inputs/serve"
w=$(mktemp -d)
s="$w/src"
mkdir -p "$s/.deps"
git archive "$(cat "$four/base.txt")" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/.deps/llama.cpp" "$s/.deps/llama.cpp"
ln -s "$PWD/models" "$s/models"
(cd "$s" && sha256sum --quiet -c "$four/parent.sha256")
gzip -dc "$four/release.patch.gz" | git -C "$s" apply --no-index --whitespace=error-all -
(cd "$s" && sha256sum --quiet -c "$d/source.sha256")
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ninja -C "$s/build/linux" -j3 check-kquants llama-server fit-screen llama-quantize
python3 -BS "$four/native.py" --source "$s" | cmp - "$four/native.log"
python3 -BS "$four/build.py" --files "$four" --source "$s" >"$w/build.json"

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
taskset -c 0,2,4 python3 -BuS "$d/startup.py" "${args[@]}" | cmp - "$d/startup.log"
for phase in check avx2 time; do
    action=check
    extra=()
    refs=()
    if [[ $phase == avx2 ]]; then extra=(--avx2); fi
    if [[ $phase == time ]]; then
        action=time
        refs=(--proof "$w/width271-check.json" --fallback "$w/width271-avx2.json")
    fi
    run="$w/width271-$phase"
    "${cmd[@]}" "$action" "${args[@]}" "${extra[@]}" "${refs[@]}" --out "$run.json" >"$run.log" 2>&1
    python3 -BS "$d/draft.py" audit --pins "$p" --out "$run.json" "${refs[@]}" | cmp - "$run.log"
done
python3 -BS "$d/history.py" "$w/width271-check.json"
python3 -BS "$d/history.py" "$w/width271-avx2.json"
python3 -BS - "$d" "$w" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import collect

work = Path(sys.argv[2])
raw = {p.name: p.read_bytes() for p in work.glob("width271-*.*")}
records = collect.replay(raw, (work / "launch.sha256").read_bytes())
stats = records["time"]["timings"]
print("D meets all conditions", stats["qualifies"])
for task, data in stats["tasks"].items():
    body = data["metrics"]["decode_ns"]["comparisons"]
    for pair in ("direct/quad", "one/quad", "three/quad"):
        result = body[pair]
        print(task, pair, round(result["paired"], 4), "wins", result["wins"], "of 8")
PY
printf 'Repeat records in %s\n' "$w"
~~~
