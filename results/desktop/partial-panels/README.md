# AVX-512 prompt panels for 28–31 tokens

A 28-token matrix fills one 16-column panel and leaves 12 real columns. This experiment fills the four spare lanes with the final real activation, runs the same AVX-512 VNNI reduction, and stores only real columns. A 31-token matrix needs one spare lane. All padding stays inside the existing 144 KiB worker workspace. The prompt IDs and attention history stay unchanged.

**The native checks passed bit for bit.** They cover Q8_0 weights, Q4_0 weights, and a Q4_0 down projection from 8,960 to 1,536 values. These checks measure numerical agreement and buffer boundaries. For model-level evidence, see [vocabulary scores](scores/) and [complete requests](requests/).

## What changed in actual requests

On one AMD EPYC 9V74 VM with three workers, the [server trials](requests/summary.md) paired 12 launches per setting and model. Each process handled an untimed warm-up, six controlled prompts and a separate English question. With padding on, all four configurations matched 32 output IDs and all 4,861,952 scores per arm. [Independent runs](scores/summary.md) also checked every vocabulary value on 48 model, graph and length combinations against upstream.

| Model and mode | Time to first token, 28–31 | Whole requests, 28–31 | Whole requests, 15 and 32 | English question, 28 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 0.6B Q8_0 | 1.069× | 1.032× | 1.038× | 1.050× |
| Qwen2.5 1.5B Q4_0, both paths | 1.080× | 1.097× | 0.960× | 0.983× |

Ratios are medians of paired sums of times with padding off divided by those with padding on. Higher favors padding. The 15- and 32-token prompts never use the new kernel. Q8's apparent whole-request gain was smaller than the change in these controls. Q4's whole-request ratio for the four eligible lengths was 1.04× when the original path went first and 1.31× in the opposite order. The English question saw no clear Q4 benefit. These results support further tests of the individual projections. The production kernels remain unchanged.

In a [follow-up comparison with the unchanged lengths](requests/noise/README.md), each pair's whole-request ratio divided by its control ratio exceeded one in 6 of 12 Q8 pairs and 10 of 12 Q4 pairs. The median of these ratios was 0.998× on Q8 and 1.130× on Q4. This comparison is exploratory. The control prompts do different amounts of work.

## When the experiment runs

Both controls default to off in the [tested patch](release.patch.gz). Set them in a fresh process because the runtime caches dispatch choices.

| Environment setting | Eligible weights |
| --- | --- |
| `LLMCPU_Q8_TAIL=1` | Q8_0 with 1–128 blocks of 32 input values |
| `LLMCPU_Q40_TAIL=1` | Q4_0 with 1–128 blocks |
| `LLMCPU_Q40_TAIL=2` | Q4_0 with 280 blocks, 1,536 output rows and the large projection enabled |
| `LLMCPU_Q40_TAIL=3` | Both Q4_0 cases |

The dense matrix path checks the original CPU or CPU_Mapped tensor, type, data pointer, shape and strides. It accepts widths 28–31 only. A local tile needs 16–128 output rows and enough space in the worker panel. A worker can process a full group first and then a shorter group. Repacked tensors and verification ranges stay on their existing paths. A signed activation code of −128 makes the panel decline before it stores any result, allowing the ordinary kernel to retry.

The low-level functions also exercise widths 12–15, 44–47 and 60–63 when the workspace permits. Those direct tests check the helper functions independently of the narrower model dispatch rule.

## Native results

| Q4_0 mode | [Protected-buffer FP32 comparisons](native/logs/q4-guard.txt) | Accepted calls | Decline checks | Additional direct comparisons in check-kquants |
| --- | ---: | ---: | ---: | ---: |
| [0, disabled](native/logs/kq4-0.txt) | 0 | 0 | 2 | 0 |
| [1, ordinary](native/logs/kq4-1.txt) | 267,144 | 192 | 333 | 232,920 |
| [2, down projection](native/logs/kq4-2.txt) | 177,944 | 128 | 285 | 84,248 |
| [3, both](native/logs/kq4-3.txt) | 445,088 | 320 | 429 | 317,168 |

The [Q4_0 guard](native/q4-guard.cpp) places its arrays against protected pages, reverses output order, fills padding with sentinels and checks all four rounding modes against the linked CPU vector dot product. Mode 3 repeats coverage of the separate settings. The totals in the table overlap. The 19 processes also cover malformed settings, incompatible options and disabling the large projection.

The [Q8_0 guard](native/guard.cpp) checked **353,932 FP32 values**, including 36 dense matrix tests. It protects each real input column and weight row, checks cancellation and extreme values, and compares all four rounding modes. A link wrapper saw 1,128 calls and 258 acceptances. The 519 decline checks count explicit sentinel or validation checks, so subtracting acceptances from attempts gives a different number. All 16 [disabled or incompatible settings](native/logs/q8-cases.json) declined. The [process summary](native/logs/q8-guard.txt) includes the successful enabled case.

The complete [Q8_0 check-kquants log](native/logs/kq8.txt.gz) contains the partial-panel trace. The [AVX2 control](native/logs/legacy.txt.gz) requested both experiments with AVX-512 and VNNI disabled. It passed AVX2 dispatch checks with no AVX-512 panel trace. This control used the same machine.

## Check the evidence

From this directory, run the following commands with Python 3. No model, compiler or network connection is needed.

```bash
python3 -BS verify.py
python3 -BS test_verify.py
sha256sum -c SHA256SUMS
```

The [source manifest](source.json) identifies the tested commit, staged tree, patch bytes, eight changed files, binaries and raw logs. The [native reproduction instructions](native/REBUILD.md) show how to replay the patch and run the guard programs against a new build. Kernel verification is separate from timing, model scoring and profiling.
