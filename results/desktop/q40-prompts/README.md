# Q4_0 prompts on AVX2 and 256-bit VNNI

For 128-token prompts, AVX2 ran **1.43× faster on SmolLM2 135M** and **1.21× faster on Qwen2.5 1.5B**. With 256-bit VNNI the gains were **1.95× and 1.80×**. Each comparison changes only the prompt kernel at that instruction width. Across both files the six score checks per file agreed on all **91,696,128 scores**, counting each position once.

The model tests ran on an AMD EPYC 9V74 Linux VM with three CPU workers on logical CPUs 0, 2 and 4, no GPU layers and original mapped GGUF weights. Each launch warmed up, then timed two repetitions of separate synthetic prompt and 16-step generation workloads. Rates are in tokens/s.

Both sides use the same single-token Q4_0 kernel. Only the prompt kernel changes. The generation columns serve as a control for timing variability. The 256-bit VNNI mode uses AVX-512VL on this host. Product traces cover the entire launch, including warmup.

The tables show the median of each launch’s median token rate. Ratios use the median of within-round rate ratios. Parentheses count strict wins over paired rounds.

## Default prompt kernels

Five modes rotate over ten rounds. Each score check includes the stock and upstream b13171 checkers. The stock arm disables custom kernels in the same binary, so its ratio captures all kernel differences.

| Model | Input | ISA | Stock prompt | Prompt off | Prompt on | On / off | On / stock | Decode off | Decode on | Decode on / off |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 135M | 128 | AVX2 | 442.76 | 449.05 | 582.41 | 1.427× (9/10) | 1.283× (10/10) | 187.08 | 190.03 | 1.048× (8/10) |
| SmolLM2 135M | 128 | 256-bit VNNI | 442.76 | 425.61 | 806.20 | 1.947× (10/10) | 1.779× (10/10) | 183.68 | 189.08 | 1.099× (7/10) |
| Qwen2.5 1.5B | 128 | AVX2 | 43.03 | 42.45 | 54.65 | 1.212× (9/10) | 1.289× (9/10) | 22.07 | 23.75 | 0.946× (4/10) |
| Qwen2.5 1.5B | 128 | 256-bit VNNI | 43.03 | 43.85 | 78.84 | 1.798× (10/10) | 1.910× (10/10) | 23.88 | 23.19 | 1.025× (5/10) |

The default runs are available for [SmolLM2](smol.json) and [Qwen2.5](qwen.json). Both prompt settings used the same Q6_K output layer on Qwen. With AVX2 that layer kept the upstream single-token dot. The earlier pilot used a separate experimental AVX2 dot. Compare the paired columns within the same run. Differences in the generation columns give a sense of the timing variability.

## Warm server requests

On 256-token input with 16 tokens of output, SmolLM2 completed **1.37× faster with AVX2** and **1.57× faster with 256-bit VNNI**. Qwen2.5 completed **1.45× and 1.67× faster**. All 32 pairs finished sooner with the new kernels. Short requests varied more. The 22-token SmolLM2 code prompt finished sooner in three of eight AVX2 pairs. All delivered IDs and text hashes agreed across the paired runs.

The [server measurements and commands](requests.md) include first-token times, complete requests, generation controls and the four raw reports.

## Opt-in pilot

The pilot explicitly enabled and disabled narrow prompts and used two four-mode Williams cycles. It checked the stored b13171 score digests. The pilot retained a shared score digest after the mode checks.

| Model | Input | ISA | Prompt off | Prompt on | On / off | Decode off | Decode on | Decode on / off |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 135M | 8 | AVX2 | 327.87 | 374.20 | 1.129× (5/8) | 175.97 | 182.65 | 0.982× (4/8) |
| SmolLM2 135M | 8 | 256-bit VNNI | 292.18 | 515.52 | 1.707× (8/8) | 172.80 | 168.36 | 0.936× (3/8) |
| SmolLM2 135M | 29 | AVX2 | 410.86 | 538.86 | 1.278× (8/8) | 187.28 | 196.99 | 0.973× (3/8) |
| SmolLM2 135M | 29 | 256-bit VNNI | 403.07 | 653.33 | 1.594× (8/8) | 197.07 | 203.34 | 1.020× (6/8) |
| SmolLM2 135M | 128 | AVX2 | 433.67 | 616.75 | 1.468× (8/8) | 194.40 | 207.59 | 1.124× (5/8) |
| SmolLM2 135M | 128 | 256-bit VNNI | 421.93 | 830.26 | 2.017× (8/8) | 195.78 | 206.85 | 1.064× (7/8) |
| Qwen2.5 1.5B | 128 | AVX2 | 48.49 | 64.76 | 1.335× (8/8) | 23.13 | 22.19 | 0.982× (4/8) |
| Qwen2.5 1.5B | 128 | 256-bit VNNI | 47.20 | 86.78 | 1.777× (8/8) | 23.99 | 25.14 | 1.040× (4/8) |

The pilot tested [8](pilot-smol-8.json), [29](pilot-smol-29.json) and [128](pilot-smol-128.json) prompt tokens on SmolLM2 and [128 on Qwen2.5](pilot-qwen-128.json). On SmolLM2, the eight-token AVX2 result was the least consistent, with five wins in eight rounds. The 29-token case tests an uneven final group.

## Score checks

All reports match the published model, input, top-ID and full-logit hashes across 456 fixed positions. The logits count is per input stream.

| Model | Vocabulary | Logits | Logit SHA-256 |
| --- | ---: | ---: | ---: |
| SmolLM2 135M | 49,152 | 22,413,312 | `3fd00a471955db60d1f60d2fdf88053b17cbfe5c432d04da1d378891ac13c5df` |
| Qwen2.5 1.5B | 151,936 | 69,282,816 | `73dc4120360cde621586af8786a80fa31acd30cd8a4c619a78ae598533f84b6c` |

The output checks also compare winning token IDs. The [initial SmolLM2](../mapped-q40/initial-smollm2-135m-q4-0.json) and [Qwen2.5](../mapped-q40/initial-qwen2.5-1.5b-q4-0.json) reports give the independent b13171 references. Kernel checks cover both the score runs and each timed launch.

## Synthetic GGML graph experiments

Each cell gives the median of per-shape stock / candidate elapsed-time ratios across seven matrix shapes at a given column count. The final two columns combine all 28 shapes. Exploratory variants used six alternating paired rounds per shape and the final candidate used eight. The fixtures checked graph output bytes and worker placement. The [seven-way trial](graph-variants.json) and [selected kernels](graph-selected.json) retain rounded per-shape medians. The raw individual samples were unavailable for this part of the study.

| Series | Variant | 8 | 16 | 32 | 128 | Median | Shapes faster |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exploratory | `avx2` | 1.247× | 1.277× | 1.255× | 1.248× | 1.255× | 27/28 |
| Exploratory | `corrected` | 1.191× | 1.282× | 1.304× | 1.266× | 1.275× | 27/28 |
| Exploratory | `avx2-eight` | 1.300× | 1.254× | 1.267× | 1.261× | 1.268× | 28/28 |
| Exploratory | `vl` | 1.321× | 1.298× | 1.326× | 1.281× | 1.297× | 28/28 |
| Exploratory | `compact` | 1.418× | 1.619× | 1.642× | 1.622× | 1.608× | 28/28 |
| Exploratory | `compact-eight` | 1.558× | 1.616× | 1.583× | 1.612× | 1.608× | 28/28 |
| Exploratory | `vl3` | 1.346× | 1.845× | 1.995× | 2.098× | 1.852× | 28/28 |
| Final candidate | `avx2` | 1.279× | 1.273× | 1.261× | 1.266× | 1.268× | 27/28 |
| Final candidate | `vl` | 1.617× | 1.936× | 2.019× | 1.987× | 1.953× | 28/28 |

The initial AVX2 and VNNI variants tried several ways to compensate for the activation or weight offset. The compact layout stores biased activation bytes. The `vl3` variant adds a 3×8 register tile on hosts with AVX-512VL. The selected VNNI path uses that tile for eligible inputs and the compact layout for smaller groups or wider matrices.

## How the prompt kernels work

The [matrix dispatcher](../../../src/desktop/matrix.cpp) selects the new path for plain Q4_0 GGUF rows after GGML converts the inputs to Q8_0. It needs at least eight prompt positions, at least 16 rows per worker and 8–512 blocks of 32 weights. The 512-bit path still takes precedence. Repacked matrices, expert batches, unsupported pitches and shorter prompts stay on their existing paths.

* **AVX2** uses [unsigned nibbles and signed activations](../../../src/desktop/kquants.S). The worker prepares a correction of −8 times each group of four activation codes. The two-product partial sums fit in signed 16 bits. Up to eight inputs share a weight unpack.
* **256-bit VNNI** stores each activation code plus 128. It subtracts 128 times the signed weight sum for each group of four. This keeps the activation panel smaller, which helps the widest matrices.
* **AVX-512VL** can use the additional registers for a [three-row by eight-input tile](../../../src/desktop/kquants_vl.S) with 24 independent accumulators. When at least two such groups fit in the existing 144 KiB worker buffer, the tile can reuse decoded weights across groups. The CPU and OS must both enable the required register state.

The [input checks](../../../src/desktop/q40raw.inc) reject a panel before its first store if any activation code is −128. This preserves the linked GGML routine's signed-byte behavior. A separate check handles builds where the native single-row dot and the matrix multiply differ on that corner case. Each accepted panel keeps the original FP32 multiply-add and reduction order.

We checked padded strides, cancellation, signed zero, partial groups and all four rounding directions. A separate 162-case comparison exercised three-worker GGML graphs across widths 576, 1,536, 4,096 and 8,960. The fallback also ran under a Haswell CPU emulator. The Windows checks covered assembly, cross-compilation and register preservation through the Linux ABI test. We had no native Windows or VEX-only AVX-VNNI machine for performance testing.

## Reproduce

Build the [desktop runtime](../../../DESKTOP.md#linux-x86-64) and the [independent checker](../mxfp4.md#reproduce). Select three available physical cores and adjust the masks. For an AVX2-only host, add `--only-avx2` and use six rounds for the three modes.

~~~sh
python3 scripts/fetch_desktop.py smollm2-135m-q4-0 qwen2.5-1.5b-q4-0
for model in smollm2-135m-q4-0 qwen2.5-1.5b-q4-0; do
    taskset -c 0,2,4 python3 scripts/bench_avx512.py "$model" \
        --bin-dir build/linux/bin --reference-dir build/upstream/bin \
        --threads 3 --mask 0x15 --no-repack --compare-q40-prompt \
        --prompt 128 --generate 16 --rounds 10 --repeats 2 \
        --out "local-runs/q40-$model.json"
done
~~~

For individual kernel tests run `LLMCPU_VNNI=0 build/linux/bin/check-kquants --q40-prompt256` or `LLMCPU_AVX512=256 build/linux/bin/check-kquants --q40-prompt256`. Set `LLMCPU_Q40_PROMPT_256=0` before a normal launch to disable the narrow prompt optimization while retaining single-token acceleration. Use `LLMCPU_RAW_Q40=0` for the control that disables the mapped generation and prompt kernels together.
