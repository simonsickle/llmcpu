# Choosing one or three draft tokens during Qwen3 generation

[Results](summary.md) · [Answers and paired samples](captures.json) · [Server patch](release.patch.gz) · [Build record](build.json) · [Native checks](native.log)

A small model can save the larger model a pass by guessing its next token. Three guesses can save more passes, but a miss on the first guess wastes the other two. In the [fixed-limit comparison](../summary.md), three guesses with the four-input kernel helped most on JSON and slowed down prose advice. This experiment uses **four new questions** to test whether recent agreement can tell the server when to try a longer prediction.

## How the server chooses

The [controller](patch.py) follows the expected-progress idea in [STBLarge §4.4](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf). The target always makes the final decision. It can return a matching prefix and one more token. Ignoring early stops, if each next guess has the same conditional probability `p` of matching, a one-guess pass delivers `1 + p` tokens in expectation. A three-guess pass delivers `1 + p + p² + p³`. Dividing the second estimate by the first gives `1 + p²`.

In the [previous measurements](../captures.json), one guess took a median 15,616.05 ms across 128 checks. Three guesses with the four-input kernel took 15,446.89 ms across 86 checks. Dividing each generation time by its check count gives about 122 ms and 180 ms per pass, a cost ratio of 1.47×. We used **1.5×** as a fixed estimate before this trial. The actual ratio depends on the models and machine. The controller never reads the current run's clocks.

1. At the start of each request, clear the history. Record a hit for each accepted guess, then one miss if the target accepted fewer than were offered. Ignore guesses beyond that first mismatch.
2. Keep the last 16 outcomes. For `H` hits in `N` outcomes, estimate `p = (H + 1) / (N + 2)`. This adds one prior hit and one prior miss.
3. Choose three guesses only if there is room for three plus the target's own token and `1 + p² > 1.5`. The exact integer test is `2 × (H + 1)² > (N + 2)²`. Otherwise choose one if possible. With only one output position left, the target predicts it directly.

For example, the first two passes try one guess each. If both guesses match, `p` reaches 3/4 and the next pass can try three. A miss on its first guess reduces `p` to 3/5, so the following pass goes back to one. The [trace check](trace.py) reconstructs this sequence from accepted prefixes and verifies `llmcpu simple adapt H N W` before each adaptive pass, where `W` is the chosen number of guesses.

## Four settings

| ID | Driver setting | Draft limit | Two-input kernel | Four-input kernel |
| --- | --- | --- | --- | --- |
| A | `direct` | No draft | Ordinary | Ordinary |
| B | `one` | One | Split | Ordinary |
| C | `quad` | Three | Split | Split |
| D | `adaptive` | One or three | Split | Split |

All settings request the [four-row kernel](../../../../avx512/q4-decode/four/README.md) for eligible single-input Q4_K products. Verification consumes the previous token and the proposed tokens together, allowing [two inputs](../../../../avx512/q4-decode/two/streams/serve/README.md) or [four inputs](../../../../avx512/q4-decode/four-inputs/serve/README.md) to share a weight block. The switches apply to both models. Near the output limit C can use two guesses. D chooses one if only two guesses would fit.

**C/D isolates the controller.** B/D compares it with a single guess. A/D includes the cost of the draft. Only D sets `LLMCPU_SIMPLE_ADAPT=1`. It requires the checked CPU draft path, compatible Qwen tokenizers, one uncached greedy text sequence, a draft maximum of three and valid cache positions. The bundled `--draft-model` launcher already requests the tokenizer and cache checks.

The [native tests](native.py) exercise generated server and sampler code with [scripted decisions](check.cpp), including resets and ineligible requests. They compare all 131,071 possible hit histories up to length 16 with an independent implementation. The [build verifier](build.py) checks the compiled objects, dependencies and executables.

## What the comparison checks

The [driver](draft.py) runs one Qwen3 4B Instruct 2507 Q4_K_M target on three Linux workers pinned to logical CPUs 0, 2 and 4. The smaller model is Qwen3 0.6B [converted from Q8_0 to Q4_K_M](conversion.json). Both use mapped weights. Each server has one 2,048-position slot and a 512-token microbatch limit. Prompt reuse, checkpoints, context shifts, server warm-up and GPU layers are off.

The four [messages](trace.py) ask the model to explain why a metal spoon feels colder than a wooden one, write a Python `clamp` function, convert eight sensor readings to JSON and translate a train notice into Spanish. Each allows up to 96 tokens and can end naturally. The same arithmetic question opens and closes every launch. Both replies must give `4` followed by the end token within 16 tokens.

- One diagnostic requires AVX-512 VNNI. A second forces AVX2 on the same host with `LLMCPU_AVX512=0` and `LLMCPU_VNNI=0`. Within each path, B, C and D must match A on the prompt IDs, delivered IDs, text, stopping reason and digest of all 151,936 target FP32 scores at every delivered position. Each draft setting has its own sequence of acceptance decisions.
- The [earlier startup check](../startup.log) found that the server's two-token rollback probe could trigger the two-input kernel before any chat. The comparison counts actual verification passes separately. C must use a three-guess pass for every request. D must exercise both widths across the four measured chats in each launch.
- Count the delivered tokens as target calls plus accepted guesses minus undelivered bonuses. A [matching end token](../../../early-stop/README.md) before the final proposal counts as the target's decision. The resulting terminal miss in the history cannot affect a subsequent pass. A match on the final proposal can leave an unused bonus. Neither rejected branches nor unused bonuses count toward delivered scores.

Agreement with direct generation measures consistency on these questions. Answers can still contain mistakes or reach the output limit. The checks never run generated code.

## When the adaptive setting qualifies

Both diagnostics must pass before timing. The timed launches keep decision and delivery traces, omit score logging and must reproduce the corresponding AVX-512 answers and decisions. Eight rounds run in the order `ABDC BCAD CDBA DACB DACB CDBA BCAD ABDC`. Each round starts four fresh servers in sequence and uses the same question order in all four. The first measured question rotates each round. Every setting occupies each launch position twice.

Generation time runs from the first token to the last. Complete request time runs from submission through stream closure and includes prompt evaluation. These intervals exclude server startup, template rendering, tokenization and both arithmetic requests. Reading the GGUFs for verification can warm the file cache. A fresh command also pays for loading the models.

For the separate cost per confirmed token, the collector adds the draft and verification timers and divides by the tokens those passes delivered. The first prediction and any final direct step fall outside that calculation.

The [collector](collect.py) sums each interval over the four measured chats within a launch. It divides the comparison time by D's time within each round. Above one favors D. Before rounding, **each** of A/D, B/D and C/D must meet all four conditions.

- The median generation ratio exceeds 1.03× and D wins at least six of eight rounds. Ties earn no wins.
- The median generation ratio exceeds 1.00× both when D runs first in the pair and when it runs second. The ratio of generation times summed over all rounds exceeds 1.01×.
- Each individual chat's median generation ratio reaches 0.95×.
- The median complete request ratio reaches 1.00×.

This rule tests whether to consider D as a preset. The archive keeps the measurements even if D falls short. Repeating four questions on one CPU gives limited evidence for other workloads.

## Replay offline

Use Bash and Python 3.11 or newer from the repository root. Keep the [fixed-limit study](../README.md), [earlier draft runner](../../paired/draft.py) and their dependencies in place. Offline checks need no model files or server.

~~~bash
set -euo pipefail
d=results/desktop/draft-model/two/widths/adaptive
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_trace.py" -v
python3 -BS "$d/test_draft.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

Add `--history` in a checkout with the recorded Git revision to verify the [parent files](parent.sha256) and replay both the archived patch and the generator. Once all three phases are available, check completeness and verify the timing transcript byte for byte.

~~~bash
set -euo pipefail
d=results/desktop/draft-model/two/widths/adaptive
python3 -BS "$d/collect.py" --complete
python3 -BS "$d/draft.py" audit --pins "$d/launch.sha256" --out "$d/raw/adapt281-time.json.gz" \
    --proof "$d/raw/adapt281-check.json.gz" --fallback "$d/raw/adapt281-avx2.json.gz" |
    cmp - <(gzip -dc "$d/raw/adapt281-time.log.gz")
~~~

## Repeat on Linux

Follow the [desktop prerequisites](../../../../../../DESKTOP.md#linux-x86-64). Use llama.cpp b13171 in `.deps/llama.cpp` and the original `qwen3-4b` and `qwen3-0.6b` downloads under `models`. Use an idle AVX-512 VNNI host with CPUs 0, 2 and 4 available, GNU Binutils and a C++17 toolchain with AddressSanitizer and UndefinedBehaviorSanitizer. Run CMake with the same compiler that `c++` selects. Set `TMPDIR` to a filesystem with execution enabled and space to build and requantize. A different build path can change the server digest. The commands use a fresh [source tree](source.sha256) and launch manifest and keep the archived records intact.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/draft-model/two/widths/adaptive"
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

cp "$d"/{parent,source,before,after}.sha256 "$w/"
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
        refs=(--proof "$w/adapt281-check.json" --fallback "$w/adapt281-avx2.json")
    fi
    run="$w/adapt281-$phase"
    "${cmd[@]}" "$action" "${args[@]}" "${extra[@]}" "${refs[@]}" --out "$run.json" >"$run.log" 2>&1
    python3 -BS "$d/draft.py" audit --pins "$p" --out "$run.json" "${refs[@]}" | cmp - "$run.log"
done
python3 -BS - "$d" "$w" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import collect

work = Path(sys.argv[2])
raw = {p.name: p.read_bytes() for p in work.glob("adapt281-*.*")}
stats = collect.replay(raw, (work / "launch.sha256").read_bytes())["time"]["timings"]
print("D meets all conditions", stats["qualifies"])
for task, data in stats["tasks"].items():
    pairs = data["metrics"]["decode_ns"]["comparisons"]
    for key in ("direct/adaptive", "one/adaptive", "quad/adaptive"):
        print(task, key, round(pairs[key]["paired"], 4), "wins", pairs[key]["wins"], "of 8")
PY
printf 'Repeat records in %s\n' "$w"
~~~

To try D after the build above, use the same shell. Omit `LLMCPU_SIMPLE_ADAPT` to use C. To try B, also omit `LLMCPU_Q4_FOUR` and change `--draft-tokens` to `1`.

~~~bash
LLMCPU_Q4_GEMV4=1 LLMCPU_Q4_TWO=split LLMCPU_Q4_FOUR=1 LLMCPU_SIMPLE_ADAPT=1 \
    python3 "$s/scripts/local.py" qwen3-4b \
    "Give two reasons a metal spoon feels colder than a wooden spoon in the same room. Use everyday language in three short sentences." \
    --draft-model "$proposal" --draft-tokens 3 --weights mapped --threads 3 --ctx 2048 --steps 96
~~~
