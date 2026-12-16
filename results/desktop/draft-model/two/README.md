# Verifying one proposal at a time on Qwen3 4B

[Results](summary.md) · [Counts and paired samples](captures.json) · [Launch inputs](launch.sha256) · [Draft conversion](conversion.json)

A smaller language model can suggest the next token. The target can score the current position and the proposed continuation together. When their choices agree, the target can release two tokens in one pass. A rejection still commits the target's choice at the first position. The second score row then describes a branch the reader never sees.

This experiment asks whether that extra progress pays for running the small model, and how much of the result comes from the AVX-512 VNNI product for two inputs. It uses the [existing Q4_K server](../../avx512/q4-decode/two/streams/serve/README.md), unchanged. There is no new kernel, model training or GPU comparison.

## Four settings

| ID | Setting | Singleton Q4_K rows | Proposal cap | Two-input Q4_K product |
| --- | --- | --- | ---: | --- |
| A | plain | Original | 0 | Ordinary |
| B | x4 | Groups of four | 0 | Ordinary |
| C | draft | Groups of four | 1 | Ordinary |
| D | split | Groups of four | 1 | Four streams |

B, C and D set `LLMCPU_Q4_GEMV4=1`. D also sets `LLMCPU_Q4_TWO=split`. These process settings apply to eligible matrices in either model. C and D use the same greedy proposal policy, stable target order, tokenizer check and draft KV reuse. B/D tests the draft and split product together against the direct four-row path. C/D isolates the extra two-input setting. First-use markers confirm dispatch and cannot count individual matrix operations.

The [driver](draft.py) launches one mapped CPU server at a time on Linux CPUs 0, 2 and 4. The target is Qwen3 4B Instruct 2507 Q4_K_M. The proposal model is Qwen3 0.6B requantized from Q8_0 to Q4_K_M. Each model uses the same three workers and CPU mask. The target context has 2,048 positions and the microbatch limit is 512. Prompt caching, context shift, checkpoints, GPU layers and server warm-up are disabled.

## Work and numerical checks

Each fresh server handles five uncached raw completions in a fixed order. The [requests and expected input IDs](trace.py) are stored with the driver.

| Request | Input tokens | Output tokens | Purpose |
| --- | ---: | ---: | --- |
| Warm-up | 12 | 6 | Exercise the server before measurement |
| Prose | 24 | 48 | Continue a guide to slow database queries |
| Code | 19 | 48 | Continue a Python merge function |
| Copy | 60 | 48 | Continue a repeated passage |
| Reset | 12 | 6 | Repeat the warm-up and check for stale state |

All requests use temperature zero and ignore EOS to compare fixed work. These continuations can stop mid-answer. Matching outputs establish parity with the direct model on this workload. They do not establish answer quality.

The automatic check requires AVX-512 VNNI. The second check forces both `LLMCPU_AVX512=0` and `LLMCPU_VNNI=0` on the same host. The kernel selectors stay set in B, C and D and must fall back. Within each CPU mode, every setting must preserve input IDs, delivered IDs, text, stops and the digest of all 151,936 target FP32 scores before sampling at every committed position. That covers 23,702,016 scores per setting. The draft verdicts must agree between C and D. Differences across CPU modes are reported separately.

The [collector](collect.py) reconstructs committed positions from the window decisions. It counts discarded second rows separately, reconciles the server's totals and draft cache updates, and checks the launch order, markers, target calls and client clocks. Each accepted proposal saves one target call. Timing requires both score checks and preserves the automatic run's answers and decisions. Timing keeps delivery IDs and window traces but omits the score digests.

## Cost per confirmed token

[STBLarge §4.4](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf) motivates measuring work per confirmed token. Here the proposal limit stays fixed. For `N` one-token windows with `K` accepted proposals, the windows confirm `N + K` tokens. The measured progress per window is `1 + K/N`.

For each round we sum the internal draft and verification microseconds, including draft cache catch-up, and divide by `N + K`. This window cost omits the prompt and any unpaired final step. The [window timer](../../../../src/desktop/draft.hpp) and [cache handling](../../../../src/desktop/simple_kv.cmake) define those boundaries. Higher acceptance alone cannot show a latency gain.

The client records first-token arrival, first-to-last arrival and complete request time separately. A first-to-last interval includes 47 later tokens per request, including any unpaired final step. Complete time covers all 48 outputs, prompt processing and stream closure. Tokenization, server startup, warm-up and reset stay outside the comparison. Each round sums the three measured intervals of each kind before computing ratios. The decoder therefore covers 141 continuation tokens per setting per round and complete time covers 144 delivered tokens. Timer medians are taken across rounds.

## Decision rule fixed before timing

Eight rounds use the Williams sequences `ABDC BCAD CDBA DACB DACB CDBA BCAD ABDC`. Each setting appears twice in each position. Each ordered pair of neighbors occurs twice. For any comparison the left setting runs first in four rounds and the right setting runs first in four.

For each pair, divide left duration by right duration within the same round. A ratio above one favors the right setting. D qualifies only if it satisfies **all** of these conditions separately against both A and B.

- The median paired first-to-last ratio across the three summed requests exceeds 1.03×.
- D is strictly faster in at least six of eight first-to-last comparisons. Ties earn no wins.
- Both order-specific medians and the ratio of summed first-to-last durations exceed 1.00×.
- Every individual request's median paired first-to-last ratio reaches 0.98×.
- The median paired complete-request ratio across the three summed requests reaches 1.00×.

The same tests are reported for all six pairs, including the incremental C/D effect. Decisions use exact nanosecond fractions before rounding for display. Every completed result is retained regardless of the outcome. Eight rounds on one CPU and three fixed prompts provide limited evidence for other workloads.

## Replay offline

Run from the repository root with Python 3.11 or newer. No executable or weights are needed. The collector reuses the [append-only writer](../../batching/prefix-blocks/dense/partial/collect.py), [early-stop helper](../early-stop/stop.py) and [sealed build evidence](../../avx512/q4-decode/two/streams/serve/build.json). The launch manifest replaces only the earlier study's driver with `draft.py` and `trace.py`. The 360 product files and server hash are identical. The archive keeps the original JSON and console bytes compressed separately.

~~~bash
set -euo pipefail
d=results/desktop/draft-model/two
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_trace.py" -v
python3 -BS "$d/test_draft.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

Use `--complete` to require both checks and timing. Add `--history` in a Git checkout to replay the earlier screen and reconstruct its source from the original parent and patch. The complete archive also supports inspecting the timing transcript directly.

~~~bash
python3 -BS "$d/draft.py" audit --pins "$d/launch.sha256" --out "$d/raw/cap231-time.json.gz" \
    --proof "$d/raw/cap231-check.json.gz" --fallback "$d/raw/cap231-avx2.json.gz" |
    cmp - <(gzip -dc "$d/raw/cap231-time.log.gz")
~~~

## Repeat with the original deployment

Use the [prior Linux build instructions](../../avx512/q4-decode/two/streams/serve/README.md) and point `s` at that source tree with its original executable, b13171 dependencies and model links. The driver requires the exact server SHA-256 recorded in `launch.sha256`. A differently linked rebuild may have another hash and fail this check.

The conversion record identifies the Q8_0 source, the original quantizer and the smaller GGUF used here. A rebuilt quantizer may have different executable bytes. Verify the actual proposal file's length and digest before using it.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/draft-model/two"
s=/path/to/original/two-input/source
w=$(mktemp -d)
proposal="$w/qwen3-proposal.gguf"
(cd "$s" && sha256sum -c --quiet "$d/source.sha256")
cmake --build "$s/build/linux" --target llama-quantize
"$s/build/linux/bin/llama-quantize" --allow-requantize \
    "$s/models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf" "$proposal" Q4_K_M 3
test "$(stat -c %s "$proposal")" = 396704416
printf '%s  %s\n' 15e434d8ddf0af38fe3f7003af6ce6eac4edada6df34324aa45979f9cc79f02e "$proposal" | sha256sum -c -

cmd=(taskset -c 0,2,4 python3 -BuS "$d/draft.py")
args=(--source "$s" --pins "$w/launch.sha256" --draft-model "$proposal")
"${cmd[@]}" prepare "${args[@]}"
cmp "$w/launch.sha256" "$d/launch.sha256"
"${cmd[@]}" preflight "${args[@]}"
for phase in check avx2 time; do
    action=check
    extra=()
    refs=()
    if [[ $phase == avx2 ]]; then extra=(--avx2); fi
    if [[ $phase == time ]]; then
        action=time
        refs=(--proof "$w/cap231-check.json" --fallback "$w/cap231-avx2.json")
    fi
    run="$w/cap231-$phase"
    "${cmd[@]}" "$action" "${args[@]}" "${extra[@]}" "${refs[@]}" --out "$run.json" >"$run.log" 2>&1
    python3 -BS "$d/draft.py" audit --pins "$w/launch.sha256" --out "$run.json" "${refs[@]}" | cmp - "$run.log"
done
~~~

Keep repeat observations separate. The collector's `--compare DIRECTORY` option verifies the archived JSON and console logs against the byte-identical originals from the capture host.
