# Reducing the memory needed for Qwen2.5 vocabulary scores

In the standalone Linux BF16 engine, `--screen-head` reduces the extra storage used by the output layer by **64.48 MiB on Qwen2.5 0.5B** and **112.64 MiB on Qwen2.5 1.5B**. Each model returned the same 256 generated token IDs as full scoring. The speed results were mixed. This is an optional setting for direct, single-stream greedy decoding on a CPU with AVX-512 BF16 and VNNI.

## Memory

The normal implementation packs a second, lossless copy of the tied vocabulary weights. With screening, a smaller INT8 representation plus error bounds replaces that copy. The original BF16 weights remain mapped for embeddings and exact rescoring. The table counts the auxiliary arrays at their logical sizes. It also shows the median within-pair saving in process peak resident memory, which includes pages outside the output layer.

| Model | Packed head | Screen data | Auxiliary saving | Peak RSS saving | Rows rescored |
|---|---:|---:|---:|---:|---:|
| [0.5B](head-q05.json) | 196.63 MiB | 132.15 MiB | 64.48 MiB | 68.69 MiB | 119,988 (0.308%) |
| [1.5B](head-q15.json) | 337.52 MiB | 224.88 MiB | 112.64 MiB | 115.49 MiB | 2,028,343 (5.215%) |

The INT8 estimate still reads every vocabulary row. Rejection saves work during exact rescoring. On 1.5B, the remaining candidates require more scattered reads of the original BF16 weights.

## Speed

Three workers on an AMD EPYC 9V74 Linux VM ran six paired rounds per file. Each pair used two fresh processes. The order alternated. The runner used group size 24, one warmup and 32 generated tokens on each of [eight prompts](../../tests/qwen/prompts.ids). Each process read the same file from the normal filesystem cache.

Rates and durations are medians. Each ratio is the median speedup **within pairs**. A ratio above 1 favors screening. Parentheses give the number of pairs won. No draft model or GPU was involved.

| Model | Vocabulary ms/token, full → screened | Vocabulary speedup | Decode tokens/s, full → screened | Decode speedup | Full-process speedup |
|---|---:|---:|---:|---:|---:|
| 0.5B | 6.02 → 5.17 | 1.184× (5/6) | 40.47 → 40.57 | 1.031× (5/6) | 1.040× (4/6) |
| 1.5B | 9.28 → 8.91 | 0.984× (2/6) | 14.85 → 15.25 | 0.964× (3/6) | 0.955× (2/6) |

Different rounds can have different host loads, so the ratio of the two medians can point in the opposite direction to the paired comparison. The small, inconsistent speed changes here favor keeping the full head as the default. Median setup times were 294 and 333 ms for 0.5B and 534 and 527 ms for 1.5B, respectively.

## Preserving the winner

1. During setup the [screen](../../src/qwen/head_screen.hpp) quantizes a row and measures its residual against the stored scale. At generation time it does the same for the current BF16 activation.
2. A VNNI dot product gives a score estimate. Write `w` and `x` for the original row and activation, and `W` and `X` for the values represented by their INT8 codes and scales. The absolute dot error is bounded by `‖w − W‖ ‖x‖ + ‖W‖ ‖x − X‖`. The implementation also allows for the rounding of the BF16 reduction, the INT8 estimate and the norms.
3. Each worker uses its best **exact** score so far. It can discard a row only when the upper bound is strictly below that score. It scores every other row using the original BF16 values and reduction order, preserving ties. An uncertain activation falls back to the complete projection. Unsupported weight values disable screening.

Use `--shadow-head` to run the packed classifier alongside the estimates. This diagnostic uses more memory. In the recorded checks it tested all **38,895,616 scores per model** against the actual bounds and rejection decisions, with zero errors or fallback activations. The previous binary, the current full head, the shadow mode and the screened head agreed on every generated ID. The screened array intentionally omits rejected logits, so use the full head for scoring or probability distributions.

## Reproduce

Use the [standalone Linux build](../../README.md) and the same tied BF16 GGUFs. Choose three physical cores on the test machine. The flags require the losslessly packed model body and a single stream, and cannot be combined with drafts, lookup, raw weights or `--score`.

```sh
make qwen
export OMP_PLACES=threads OMP_PROC_BIND=close
taskset -c 0,2,4 build/qwen models/q05/bf16.gguf --threads 3 --group 24 \
  --input tests/qwen/prompts.ids --steps 32 --screen-head --profile
taskset -c 0,2,4 python3 scripts/bench_qwen_head.py models/q05/bf16.gguf \
  --threads 3 --steps 32 --rounds 6 --out local-runs/head-q05.json
```

Repeat with `q15` for the 1.5B model. The [runner](../../scripts/bench_qwen_head.py) checks the exact output IDs, row counts, storage and process settings before measuring speed. Use `--previous PATH` for an additional independent full-head binary, or `--rounds 0` for validation alone. The JSON files include file and executable digests, the token digest, worker layout, raw timings and paired summaries. A separate 32-step replay reproduced both executable digests, the input and output hashes and every screening counter for both models.
