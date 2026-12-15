# CPU inference on a Core i9-13900K

The [Windows feature check](../../DESKTOP.md#windows-setup) and [AVX2 fallback results](avx2-fallback.md) cover older CPU configurations. Both fallback modes matched every direct token across 12 tasks on this machine. Separate AMD EPYC Linux results cover [AVX-512 throughput](avx512.md), [GPT-OSS 20B](mxfp4.md), [server startup](cpu-startup.md), [expert read-ahead](read-ahead.md) and [verified row forecasts](row-forecast.md).

The objective is elapsed time until the **complete answer** reaches the client. A fast first token helps with interactivity. It is possible to get the first token promptly and then wait for hidden reasoning, a long verification block or a slow tail of individual tokens.

The [offline guide](../../DESKTOP.md) covers installation, model hashes, setup costs, available modes and commands for reproducing the measurements. The following results come from one Windows desktop with 8 performance cores, 16 efficiency cores, 96 GB of DDR5-6600, a WD Black SN850X and an RTX 4090 with 24 GB of VRAM. Both backends use the same GGUF files and llama.cpp revision [88405c1](https://github.com/ggml-org/llama.cpp/commit/88405c1afe4557e6e90e078650d94d61a3a568aa). CUDA uses the release binary. The CPU build includes the assembly and scheduling changes in this repository. The stock comparison disables these changes in the same CPU build.

## Warm requests with the low-latency preset

Run `.\llmcpu.ps1 qwen4 --low-latency` to keep the CPU model ready for follow-up requests. The [local setup](../../DESKTOP.md) describes which files to prepare. The table uses each preset's kernel and proposal settings with all optional files available. It reports two trials per size, fixed output lengths and no prompt reuse. The direct CPU control uses the same tuned operators. CUDA uses ordinary greedy generation. Loading and preparation are separate.

First token and decode rate list **CPU preset / RTX 4090**. The three end times cover the entire request in seconds. CPU gain divides the direct time by the preset time. The last column counts matches of every generated token between the CPU preset and CUDA.

| Model | In → out | First ms | Decode tok/s | CPU direct s | CPU preset s | RTX 4090 s | CPU gain | GPU IDs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [qwen4](latency-tuned-qwen4.md) | 1 → 64 | 133 / 20 | 39.86 / 145.65 | 3.206 | 1.727 | 0.453 | 1.86× | 0/2 |
| [qwen4](latency-tuned-qwen4.md) | 32 → 64 | 348 / 34 | 32.94 / 145.97 | 3.174 | 2.269 | 0.466 | 1.40× | 0/2 |
| [qwen4](latency-tuned-qwen4.md) | 256 → 64 | 1215 / 56 | 30.49 / 146.23 | 3.969 | 3.282 | 0.487 | 1.21× | 0/2 |
| [qwen4](latency-tuned-qwen4.md) | 21 code → 96 | 193 / 31 | 51.71 / 146.75 | 4.457 | 2.034 | 0.678 | 2.19× | 0/2 |
| [qwen4](latency-tuned-qwen4.md) | 88 copy → 48 | 500 / 43 | 102.87 / 144.59 | 2.592 | 0.958 | 0.368 | 2.71× | 2/2 |
| [qwen4](latency-tuned-qwen4.md) | 323 edit → 112 | 1391 / 51 | 125.88 / 147.20 | 6.391 | 2.278 | 0.805 | 2.81× | 2/2 |
| [inkling2](latency-tuned-inkling2.md) | 32 → 64 | 443 / 55 | 17.78 / 124.01 | 3.576 | 3.987 | 0.563 | 0.90× | 0/2 |
| [inkling2](latency-tuned-inkling2.md) | 256 → 64 | 1446 / 103 | 16.71 / 124.40 | 4.701 | 5.217 | 0.609 | 0.90× | 0/2 |
| [inkling2](latency-tuned-inkling2.md) | 26 code → 96 | 355 / 50 | 34.41 / 125.36 | 5.135 | 3.117 | 0.808 | 1.65× | 2/2 |
| [inkling2](latency-tuned-inkling2.md) | 92 copy → 48 | 797 / 69 | 70.27 / 122.52 | 3.075 | 1.467 | 0.453 | 2.10× | 2/2 |
| [inkling2](latency-tuned-inkling2.md) | 379 edit → 112 | 2041 / 102 | 88.17 / 125.92 | 7.637 | 3.305 | 0.984 | 2.31× | 2/2 |
| [qwen38](latency-tuned-qwen38.md) | 32 → 64 | 694 / 44 | 9.88 / 51.57 | 14.111 | 7.092 | 1.266 | 1.99× | 0/2 |
| [qwen38](latency-tuned-qwen38.md) | 256 → 64 | 3896 / 87 | 8.43 / 51.57 | 16.896 | 11.382 | 1.309 | 1.48× | 0/2 |
| [qwen38](latency-tuned-qwen38.md) | 21 code → 96 | 565 / 36 | 12.17 / 51.59 | 19.849 | 8.374 | 1.875 | 2.37× | 0/2 |
| [qwen38](latency-tuned-qwen38.md) | 88 copy → 48 | 1507 / 47 | 36.74 / 51.59 | 11.051 | 2.787 | 0.958 | 3.97× | 2/2 |
| [qwen38](latency-tuned-qwen38.md) | 323 edit → 112 | 5247 / 112 | 41.03 / 51.65 | 28.148 | 7.957 | 2.261 | 3.54× | 2/2 |

Every preset output matched its direct CPU control, 32 of 32. The GPU returned identical IDs on 14. A different continuation can change the difficulty of subsequent tokens. Each linked report also shows time to visible text, delivery gaps and run-to-run variation.

**Choose by task.** The preset cut the 323-token edit from 6.391 to 2.278 s on Qwen4 and from 28.148 to 7.957 s on Qwen3.8. On Inkling, direct packing with fitted vocabulary search took 3.382 s at 32 → 64, faster than the block predictions at 3.987 s. For Qwen4 at 32 → 64, a 1,000× win against a 0.466 s GPU result would require an end time near 466 microseconds. The measured preset would still need about a 4,870× improvement.

## One request on a warm server

The [four-trial comparison](latency-fit.md) below combines reversible packing with a fitted three-bit search for the winning token. The CPU runs use `--exact-pack --screen-vocab-fit`. The GPU uses full offload. Each side starts from a full, uncached prompt and generates exactly the indicated number of tokens. Times are medians, including tokenization, sampling and local streaming. Decode rate excludes prefill. The [full tables](latency-fit.md) include time to visible text, median and tail gaps, variation, and token agreement.

| Model | Input → output | CPU first ms | GPU first ms | CPU tok/s | GPU tok/s | CPU end s | GPU end s | GPU advantage at end |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 35B A3B | 32 → 16 | 254 | 34 | 23.99 | 140.21 | 0.870 | 0.141 | 6.17× |
| | 32 → 128 | 257 | 28 | 24.17 | 148.96 | 5.514 | 0.887 | 6.22× |
| | 512 → 16 | 2,276 | 63 | 23.72 | 138.43 | 2.912 | 0.174 | 16.74× |
| | 512 → 128 | 2,217 | 62 | 23.70 | 147.22 | 7.579 | 0.925 | 8.19× |
| Inkling 2 Mini | 32 → 16 | 435 | 55 | 20.67 | 109.48 | 1.161 | 0.190 | 6.11× |
| | 32 → 128 | 407 | 59 | 20.87 | 126.48 | 6.484 | 1.063 | 6.10× |
| | 512 → 16 | 3,439 | 116 | 19.55 | 114.88 | 4.207 | 0.247 | 17.03× |
| | 512 → 128 | 3,393 | 109 | 19.67 | 124.81 | 9.846 | 1.126 | 8.74× |

A 1,000× win on Qwen4 at 32 → 128 would require the entire response within **0.887 ms**, about a 6,217× improvement over that CPU result. Neither backend reuses answers. Greedy CPU and CUDA sequences can diverge, so these are equal token counts. Judge the result of a particular task separately.

For a fresh server, the very first short Paris answer in this experiment took **1.50 s on CPU and 8.99 s on CUDA** for Qwen4. Inkling took **3.99 s and 7.20 s**. These are single process starts with OS file caching and prepared CPU files. The comparison changes when the model is already loaded. Do not extrapolate a startup win to generation speed or an uncached SSD read.

## When predictable output changes the comparison

For [repeated edits of a prepared survey](document-edit.md), the Qwen4 CPU server completed all four edits sooner than ordinary RTX 4090 decoding, with medians of **4.828 s versus 5.323 s** including restore. Recomputing the document favored CUDA, at 5.392 s against 7.708 s. The CPU needed 7.084 s to prepare the checkpoint once and paused for up to 2.94 s in the median restored stream. The [desktop guide](../../DESKTOP.md) explains how to reuse an unchanged document.

Qwen4 continued an 80-row port map from eight examples in **5.248 s on the CPU and 6.073 s on the RTX 4090**. The CPU proposed numeric fields by finite differences and verified all 875 guesses on the target. Both systems produced the same correct text. CUDA used ordinary greedy decoding and delivered the first token much earlier, in 62 ms versus 780 ms. In the paired task with a longer input, editing a survey report, CUDA finished in 4.816 s versus 6.534 s on CPU. The [three-run comparison](wide-tuned.md) includes both tasks, the longest pauses and every setting used.

A [four-round alternating test](ranges-direct.md) kept both servers loaded. The CPU finished first in all 16 pairs on the port map, instrument list, bin table and countdown. The median ratio of paired times ranged from 1.17× to 1.31×. The CPU finished the 1,056-token bin table in 5.612 s at 215.24 tokens/s, compared with 7.353 s at 146.49 on the 4090. The GPU still responded earlier and more evenly. The median longest pause on the CPU was 2.324 s versus 22 ms on CUDA. The GPU won all eight pairs on the survey and shorter squares tasks. Both missed the exception in every round, so neither received a win. These measurements compare **CPU proposals against ordinary greedy CUDA**. The hardware and decoding work both differ.

With its own [three-token MTP predictor](ranges-mtp.md), the 4090 won all 12 correct pairs in two rounds. For the same bin table the CPU finished in 5.591 s at 216.51 tokens/s and CUDA in 3.598 s at 308.26 tokens/s. Both delivered identical visible text and failed the exception case again. The advantage over direct CUDA depends on how each side predicts the next tokens.

On [equal planner settings](ranges-same.md), the 4090 won all 24 correct pairs in four rounds. The CPU and GPU emitted the same token IDs in every pair, including the four failed exceptions. On the bin table, both verified 1,051 of 1,051 proposals per request. CPU first token, decode rate and total time were 716 ms, 211.20 tokens/s and 5.734 s. CUDA reached 154 ms, 3,694.64 tokens/s and 0.461 s. This comparison uses the same custom server with either the CPU or release CUDA backend. The long runs of accepted tokens make the target evaluate hundreds of positions at once on both devices.

On four multiline tasks, the [CPU predictor beat direct CUDA](records-direct.md) in 11 of 16 pairs. Every pair produced the expected text on both devices. For 960 tokens of configuration data, CPU first token, decode rate and total time were 893 ms, 212.22 tokens/s and 5.411 s. Direct CUDA reached 154 ms, 145.81 tokens/s and 6.755 s. The longest median gap on CPU exceeded two seconds. With [three-token MTP on CUDA](records-mtp.md), the 4090 won all eight pairs, including the configuration task at 3.305 s versus 5.750 s.

The [same planner on four more continuations](records-same.md) also gave the same target tokens on both devices, including a requested change partway through the sequence. The GPU won all eight correct pairs.

For less predictable text, the [neural verification tests](latency-neural.md) include short generation, code completion and copying. The best CPU settings varied by workload. CUDA finished sooner in all six cases.

[Inkling's adaptive seven-token predictor](latency-block.md) with recent candidates brought the code task from 5.427 to 3.123 s and copying from 3.424 to 2.182 s. Its 64-token ordinary generation took 4.173 s versus 3.833 s for direct CPU. It remains optional.

The [longer Qwen forecasts](latency-mtp.md) tested five CPU settings on both Qwen models. All 90 output token sequences matched the [direct CPU controls](latency-budget.md) for the same inputs. With a rolling draft vocabulary and adaptive stopping on Qwen3.8, lifting the cap from seven to 15 shortened copying from 3.548 s to 3.197 s, but lengthened code completion from 8.497 s to 8.993 s. Always proposing 15 took 17.101 s on that code task. Rejected guesses still cost time.

## Which changes preserve the result?

* **All scores.** [CPU numerical checks](checks.md) compare the float32 vocabulary scores with the original CPU kernels at every tested position. [Reversible formats](reversible.md) preserve information already in the GGUF. They cannot restore information lost when the original model was quantized to Q4_K_M.
* **Just the winner.** [Fitted search](screen-fit.md) scores a small matrix, bounds the residual error, and recomputes possible winners using the original weights. This can skip many scores for greedy decoding. Do not use this shortcut to estimate probabilities. A [mathematical guide](matrix-methods.md) covers the bounds, alternatives, fallbacks and relevant papers.
* **Several tokens at once.** The target model checks proposed tokens before returning them. The [ordered verification tests](verification-private.md) and [longer spans](verification-private-long.md) compare every tested position to sequential CPU evaluation. A predictable edit can amortize weight reads across many accepted tokens. Ordinary conversation may waste the same work on rejected tokens.
* **Changed arithmetic.** Prompt reductions that change summation order are explicitly optional. A small error in a score can select a different expert or token and change the rest of an answer.

Separate experiments measured [Inkling's depth, convolution, normalization and controller kernels](layouts-ctrlmix.md) and [Qwen4's recurrent update](layouts-delta.md). For example, the combined Inkling kernels brought 1,024 → 64 from 10.94 to 9.05 seconds. In a separate [Qwen4 gate experiment](layouts-hyper.md), normalization, pipelined recurrence and the guarded vector gate together reduced median time for 1,024 → 8 from 5.05 to 4.55 seconds. All eight pairs were faster and the [full score checks](lossless-hyper.md) matched. The gate alone had a much smaller effect and needed 121–133 ms of initialization. Gains from separate trials do not add together. Each comparison lists its own controls.

## Where memory helps

* [Measured cache and RAM behavior](cache.md) includes dependent loads, streaming reads, worker placement and strip sizes. Eight performance cores read 91.21 GB/s. All 24 physical cores reached 94.11 GB/s. The 36 MiB shared L3 cannot hold a multi-gigabyte active model. Reusing small panels in L1 and L2 across prompt tokens is more useful. Hardware cache miss counters were unavailable.
* [Sliding windows of actual routes](expert-windows.md) estimate how much can be shared when the model checks several guesses. At width eight, the selected weights amount to 1.49 single-token reads on Qwen4 and 2.60 on Inkling. Both figures assume that each selected projection is read once during verification. Actual execution also pays for math and rejected guesses.
* [Replaying real output tokens](replay-windows.md) measured how much time grouping positions actually saves. For eight positions, the minimum conditional acceptance to break even on target time was 57.8% on Qwen4, 72.0% on Inkling and 31.5% on Qwen3.8. This excludes the cost of making guesses. All 401,298,048 score comparisons matched.
* [Warm Qwen4 replay](replay-warm.md) checked 128 real positions each for [short text](replay-warm/qwen4-32.json) and [code](replay-warm/qwen4-code.json). Perfect groups of 16 took 11.18 and 11.26 ms per position before the cost of drafting. At 128 positions that fell to 7.44 and 7.22 ms. Sustaining those groups would require very accurate long predictions. All 953,548,800 full-vocabulary score comparisons matched. To repeat either run with a profiling build and prepared weights, use `scripts/bench_replay.py qwen4 --input 32 --rounds 2 --steps 128 --widths 2 4 8 16 32 64 128 --tuned-ops --exact-pack --warm` and substitute `--input code` for the second prompt.
* [Expert placement](experts.md) compares computing selected experts in host RAM with transferring them into a limited GPU cache. Host computation helps when experts do not fit. Once weights are in VRAM, the GPU reads them locally. Comparing CPU RAM to the PCIe link alone gives a misleading prediction for a resident model.
* The [processor](https://www.intel.com/content/www/us/en/products/sku/230496/intel-core-i913900k-processor-36m-cache-up-to-5-80-ghz/specifications.html) exposes AVX2, FMA, F16C and AVX-VNNI here. The build uses 256-bit integer dot products. No AVX-512, AMX or general-purpose NPU was available. The UHD 770 was left disabled. The integrated GPU [shares system memory](https://www.intel.com/content/www/us/en/support/articles/000020962/graphics.html), so adding it would require a new end-to-end measurement.

## More measurements

* [AVX-512 grouped attention](kv-wide/README.md) shared cached values between query heads on Qwen3 0.6B. At a 3,584-token prompt, the median paired generation speedup over the default CPU path was 1.156×, with seven wins in eight pairs. The [score and timing checks](kv-wide/summary.md) use three workers and exclude prompt processing and sampling.
* [Regular CPU, stock and CUDA](latency.md) and [4,096 → 512 on all three models](long.md) include the dense Qwen3.8 27B control.
* [Dense and expert matrix layouts](layouts.md), [combined packing](layouts-combined.md), [prompt tiling](layouts-threshold.md) and [eight-row records](layouts-records.md) compare alternatives at matched sizes.
* [Three-bit search](screen.md), [weighted fitting](screen-fit.md), [mixed two- and three-bit codes](screen-mixed.md) and [a shared direction](screen-axis.md) report the work remaining after screening.
* [Residual sign checks](screen-sign.md) and [four-trial request timings](latency-sign.md) compare the fitted matrix with a second pass on uncertain rows. A smaller set of surviving rows did not consistently improve elapsed time.
* [Structured answers](grammar.md) and [Inkling without an initial reasoning block](grammar-answer.md) distinguish valid output from correct output. The latter uses a different prompt template.
* The result folders next to the reports contain the underlying samples. CPU checks, matched request timing and validated answer quality answer different questions. Kernel throughput alone cannot predict request time.
