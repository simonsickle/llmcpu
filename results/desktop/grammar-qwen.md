# Predicting JSON lists on a CPU

The request supplies 24 names and asks for one string per line in a JSON array. The [schema](../../tests/qwen/string-list.json) specifies the element type. It gives no names, length or ordering. The model decides what to output.

The [source predictor](../../src/desktop/suffix.cpp) observes how the target has formatted the first items. It proposes the next rows using that pattern. If the grammar already suggests a fixed run of tokens, the source may extend only that exact prefix. The bundled CPU server verifies up to 15 guesses per batch and stops at the first disagreement. Only the target sampler advances the real grammar. The same path works with an optional legal-row mask at each verified position.

## Five rounds on the list

These are warm request medians in seconds. Each of the five timed modes ran once in each position in the rotation. The last two columns give the median per-round speedup of source predictions with full target scoring. The literal control keeps the same grammar drafter with source extension disabled.

| Model | Direct | Legal rows | Literal | Source | Source + legal rows | vs direct | vs literal |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Qwen3 0.6B](grammar-qwen/qwen3-0.6b.json) | 4.317 | 4.252 | 3.074 | 1.888 | 1.908 | 2.28× | 1.66× |
| [Qwen2.5 1.5B](grammar-qwen/qwen2.5-1.5b.json) | 6.761 | 6.381 | 4.996 | 3.618 | 3.597 | 1.91× | 1.52× |

Across the five list requests with source prediction, Qwen3 accepted 520 of 520 proposed IDs and Qwen2.5 accepted 525 of 550. This includes the literal predictions within those blocks. The literal-only path got 235 of 235 and 240 of 265 accepted. Each model issued 40 source extensions in the full-scoring arm. The target produced 121 IDs per list on Qwen3 and 125 on Qwen2.5. Both formats passed the [separate line and order check](../../scripts/bench_rows.py).

The two other prompts test a city and count extracted into an object and a plain question after a constrained request. No source predictions fired on those prompts. On the object, source mode took 0.868 s and 1.331 s respectively, close to the literal-only 0.859 s and 1.320 s. On the plain question Qwen3 took 0.464 s with schema drafting enabled versus 0.412 s direct. Qwen2.5 took 0.790 s in both modes. The list result is specific to predictable inputs.

## What changed on Qwen3 4B

In a separate [Qwen3 4B test](grammar-qwen/forecast/four/summary.md), all four settings returned the 24 names in order on both AVX-512 and AVX2. Even direct generation missed the requested one-name-per-line format. The two experimental settings each had 62 of 62 proposals accepted, including 59 from wide batches and none from the early prediction. Every committed score matched direct generation on the same CPU path. The experiment required both the exact format and accepted early predictions before timing, so it supplies no speed estimate for 4B.

## Validation and setup

All **162 measured and checking requests** passed the answer checks and matched their direct CPU token digests. These include one extra full-vocabulary mask check per task for each of direct and schema generation, outside the timing rotation. The [runner](../../scripts/bench_grammar.py) checks the input and output hashes, termination, timing, active head, legal masks, proposal counts and ordered target batches. The saved runs record ordered events and per-request totals. New runs additionally record target batch widths at the delivery boundaries.

This test used three workers on CPUs 0, 2 and 4 of a Linux EPYC 9V74 VM. The servers shared the original GGUF pages, disabled prompt caching and used a 1,024-token context and a 160-token limit. Each received a separate warm-up. The records include the model and development server SHA-256. The 1.5B timings predate the new Q4_K tiled prompt kernel. A current build can therefore give different timings. There was no GPU in this comparison.

## Reproduce

Build the [desktop runtime](../../DESKTOP.md#linux-x86-64), then run the following from the checkout. Choose three available CPUs for the affinity list.

```sh
python3 scripts/fetch_desktop.py qwen3-0.6b
python3 scripts/fetch_desktop.py qwen2.5-1.5b
taskset -c 0,2,4 python3 scripts/bench_grammar.py qwen3-0.6b qwen2.5-1.5b \
    --ctx 1024 --steps 160 --rounds 5 --cases object list plain \
    --compare-source --schema-rows --weights mapped --out local-runs/grammar-qwen
python3 scripts/bench_grammar.py qwen3-0.6b qwen2.5-1.5b \
    --out local-runs/grammar-qwen --report local-runs/grammar-qwen.md
```
