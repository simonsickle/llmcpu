# Scheduling Q8_0 rows across CPU workers

Qwen3 0.6B generated **39.75 tokens/s with AVX2 and 39.66 with AVX-512** on three CPU workers. A worker that finishes its initial group of output rows can now pick up another group. The largest improvement over fixed row assignments was **14% on AVX2**. Relative to stock kernels in the same build, the improvements were much smaller.

A [single-worker AVX-512 experiment](q8-rows/prefetch/README.md) unrolled two weight blocks together and added software prefetch to each of the eight streams. The T0 hint eight blocks ahead won [49 of 60 streaming pairs](q8-rows/prefetch/summary.md) with a geometric mean of 1.128× across six shapes. At the 1,024 × 151,936 vocabulary projection, it won all ten pairs at a median 1.252×. A T1 hint sixteen blocks ahead also qualified for a model test. These are synthetic matrix measurements. They include the effect of loop unrolling.

## Prefetch during Qwen3 generation

The [four-way test](q8-rows/prefetch/serve/summary.md) compared the original loop with two-block unrolling alone and with two software hints. The table gives median paired ratios over eight rounds. Each round measures a 48-token answer about CPU caches and a 64-token library newsletter on three Linux workers. Ratios above one favor the experimental loop. The last column divides the total request time across all rounds for the original loop by that for the experiment.

| Weight option | Loop | Generation | Generation wins | Both requests | Request wins | Ratio of totals |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Mapped | Unrolled | 0.9501× | 3/8 | 0.9730× | 3/8 | 1.0010× |
| Mapped | T0, eight ahead | 1.0252× | 5/8 | 1.0392× | 6/8 | 0.9998× |
| Mapped | T1, sixteen ahead | 0.9773× | 3/8 | 0.9840× | 3/8 | 1.0177× |
| Repack allowed | Unrolled | 1.0208× | 4/8 | 1.0288× | 5/8 | 1.0281× |
| Repack allowed | T0, eight ahead | 1.0526× | 7/8 | 1.0482× | 7/8 | 1.0474× |
| Repack allowed | T1, sixteen ahead | 1.1107× | 7/8 | 1.1445× | 7/8 | 1.0922× |

Both runs used the same Q8_0 decoder and neither reported a repacked weight buffer. The mapped trial ran first. The T0 hint improved the median generation ratio in both trials, but it lost when it ran first in the mapped trial. The T1 hint gave the fastest median paired result in the second trial and lost the first. These measurements cannot establish a benefit from changing how the server loads weights.

All 16 diagnostic launches, including the AVX2 controls, agreed on 130 generated IDs and the hashes of all 19,751,680 vocabulary scores. The [Windows assembly checks](q8-rows/prefetch/serve/windows/README.md) exercised the calling convention on Linux. The original loop remains the default.

### Rule for the repeat

Repeat the measurements with the same three workers, server binary and diagnostic records. Start with repacking allowed and then run the mapped case. Keep all 16 new pairs. Compare each loop with the original.

A loop qualifies for consideration only if it passes the following checks for **both generation and complete requests**.

* Each new set of eight pairs has a median ratio above 1.
* Across the 16 new pairs, the median ratio exceeds 1.03, the loop wins at least 11 times and both launch-order medians exceed 1.
* Across all 32 pairs, it wins at least 21 times and the ratio of total durations exceeds 1.02.

For time to the first token, the median ratio across the 16 new pairs must also reach 0.97. These thresholds reflect the desired size and consistency of a gain on this host. The repeat tests the same prompts again. Its results cannot establish a benefit on other prompts or processors.

The SHA-256 of the checker written before repeating the trial is `9ec7b47eaf5d818f8ef63edff628b974b5c6310598e00d58579cc47b0f4b2333`.

### Repeat results

None of the three loops met the rule. The [16 additional pairs](q8-rows/prefetch/serve/repeat/summary.md#repeat) gave median generation ratios of 0.995× for unrolling alone, 0.991× for T0 and 1.008× for T1. T0 and T1 won eight and nine of those pairs respectively. Across [all 32 pairs](q8-rows/prefetch/serve/repeat/summary.md#combined), each hint won 19 complete-request comparisons. The runtime keeps the original eight-row loop.

## Generating 64 tokens

In the [nine-way comparison](q8-rows/qwen3-0.6b.json), each row below uses the same prompt kernel for three generation settings. **Prior** uses the old single-token product and assignment. **Static** uses the new product with fixed row assignments. **Queue** uses that product with shared jobs. AVX-512 already had the wide product, so prior and static are identical there. The separate stock control disabled llmcpu optimizations and reached 37.46 tokens/s.

| ISA | Prior tokens/s | Static tokens/s | Queue tokens/s | Queue / static | Queue / prior | Queue / stock |
|---|---:|---:|---:|---:|---:|---:|
| AVX2 | 35.73 | 33.70 | 39.75 | 1.142× (7/9) | 1.126× (8/9) | 1.011× (6/9) |
| 256-bit VNNI | 35.74 | 33.91 | 37.47 | 1.083× (6/9) | 1.101× (6/9) | 1.000× (5/9) |
| AVX-512 VNNI | 35.25 | 35.25 | 39.66 | 1.078× (7/9) | 1.078× (7/9) | 1.026× (6/9) |

The four-stream products alone lost on this three-worker workload. Their static-to-prior ratios were 0.929× on AVX2 and 0.939× on 256-bit VNNI. Scheduling reversed the result. On the wide path the policy also aligns the work to groups of eight where possible, so its gain includes the changed row boundaries.

## Processing 32 prompt tokens

The stock control reached 117.75 tokens/s. The main prompt kernels stay fixed within each ISA, but the prompt workload can include the final single-token vocabulary projection.

| ISA | Static tokens/s | Queue tokens/s | Queue / static | Queue / prior | Queue / stock |
|---|---:|---:|---:|---:|---:|
| AVX2 | 137.29 | 132.87 | 0.855× (2/9) | 0.989× (4/9) | 1.126× (5/9) |
| 256-bit VNNI | 117.66 | 120.67 | 1.010× (5/9) | 0.915× (3/9) | 0.972× (4/9) |
| AVX-512 VNNI | 245.39 | 235.91 | 0.964× (4/9) | 0.964× (4/9) | 2.012× (9/9) |

The 32-token result was weaker than generation. The AVX2 queue-to-static ratios varied from 0.76× for first repetitions to 1.03× for second repetitions when analyzed separately. The [16-token AVX-512 prompt kernel](q8-prompts.md) was already enabled in both wide settings. The 2.01× gain over stock includes that earlier work.

## Reusing the prepared activation

In a [four-way experiment on single-token generation](q8-rows/activation-reuse/summary.md), each worker prepared its input once per matrix and reused it across successive groups of output rows. That cut preparations from 4,044 to 591 per step on Qwen3 0.6B and from 3,084 to 291 on GPT-OSS 20B. The count of eight-row products stayed the same.

In four rounds with eight steps per trial, reuse alone gave a median paired speed ratio of 1.000× on Qwen3 and 0.991× on GPT-OSS. Assigning vocabulary rows in groups of about 512 instead of 128 won three of four comparisons on each model, with ratios of 1.012× and 1.019×. The effect varied with launch order. Changing both settings together gave 0.880× on GPT-OSS. The default scheduler remains unchanged.

The [24-step vocabulary experiment](q8-rows/head-queue/README.md) isolates the choice of 128 or 512 output rows per ticket. The larger group cut tickets from 1,188 to 297 on Qwen3 and 1,572 to 393 on GPT-OSS. The [upstream checks](q8-rows/head-queue/summary.md) matched all 3,646,464 and 4,826,112 singleton scores, respectively. The [Linux replay](q8-rows/head-queue/rebuild/README.md) accepts new executable hashes while comparing every position with the original records.

Across 12 pairs of 24 steps each, the larger vocabulary groups won seven pairs on Qwen3 and six on GPT-OSS. The median paired speed ratios were 1.0583× and 1.0001× respectively. On Qwen3 the individual rates varied enough that the two median step times were almost identical at 21.96 and 21.93 ms. Both models keep their existing schedule.

## Earlier AVX2 prompt experiment

Before adding the queue, we varied two switches independently. These earlier binaries used fixed row assignments. The table measures the AVX2 prompt kernel against the same binary with that kernel disabled, holding the generation switch fixed. Each pair of columns comes from ten rotations with two repetitions per invocation.

| Prompt length | Old generation product | Four-stream generation product |
|---|---:|---:|
| [32](q8-rows/initial-p32.json) | 1.124× (6/10) | 1.112× (6/10) |
| [128](q8-rows/initial-p128.json) | 1.084× (8/10) | 1.177× (8/10) |
| [509](q8-rows/initial-p509.json) | 1.110× (8/10) | 1.094× (9/10) |

Across the 60 paired comparisons the median prompt improvement was 11.2% with 45 wins. Changing only the generation product gave 0.964× with 26 wins. The [earlier server comparison](q8-rows/initial-server.json) tested both new AVX2 products together against both off. The time to first token improved by 1.14–1.17×. Complete 32-token responses were 1.00×, 1.06× and 1.16× as fast for 64, 256 and 509 prompt tokens, respectively. This server experiment predates the new work queue.

## CPU implementation

- The [AVX2 implementation](../../src/desktop/q8_avx2.hpp) gathers groups of four or eight prompt positions into a 40 KiB worker buffer. It uses the signed-byte convention of the pinned x86 implementation. Partial panels write only valid outputs.
- For generation, [four independent streams](../../src/desktop/kquants.S) share each input. The narrow VNNI product shifts signed weights to unsigned codes and reuses an integer correction. Inputs that need a different signed-byte convention at −128 fall back before any work is claimed.
- The [row plan](../../src/desktop/tiles.hpp) uses GGML's existing job counter after input conversion. One job contains whole dot products. Workers never combine partial sums from different threads. Eligible matrices have 512–8,192 contiguous input values and complete four-row groups. Single-worker runs, detected NUMA systems, missing thread pools and small matrices keep fixed assignments.
- The default is at most 128 rows per job, with at least two jobs per worker. Three workers need 768 rows to use the queue at this setting. Changing the limit affects both the job size and which matrices qualify. A queue trace establishes actual use somewhere in the process. Eligibility is decided separately for every matrix.

## Verification and reproduction

We used three pinned workers on a Linux AMD EPYC 9V74 VM, no GPU layers, and the original mapped GGUF throughout. The 256-bit path used AVX-512VL. We disabled VNNI to measure AVX2 on this same machine. These results do not predict the clock speeds of an older AVX2 processor.

All nine CPU modes and an independent llama.cpp b13171 build agreed on the input IDs, winning IDs and all **69,282,816 FP32 scores** at 456 positions. The [runner](../../scripts/bench_avx512.py) also checked the actual single-token product and scheduler separately for all 81 timed invocations. A prompt tail or feature banner alone cannot establish that the new product ran. Synthetic tests included guard bytes, strides, −128 in the final row of a partial input group, and unbalanced thread claims.

Each fresh `llama-bench` process warmed both workloads before measuring them with synthetic IDs. The nine modes rotated through all nine positions. Rates are medians of the two token rates within a round, then across rounds. Each ratio is the median of within-round ratios, so dividing the displayed rates need not reproduce it. Parentheses count strict wins.

Build the [CPU runtime](../../DESKTOP.md#linux-x86-64) and the [independent reference](mxfp4.md#reproduce). Select available physical cores on your host.

```sh
python3 scripts/fetch_desktop.py qwen3-0.6b
mkdir -p local-runs
taskset -c 0,2,4 python3 scripts/bench_avx512.py qwen3-0.6b \
  --reference-dir build/upstream/bin --no-repack --threads 3 --mask 0x15 \
  --compare-q8-one all --q8-one-grain 128 --prompt 32 --generate 64 \
  --rounds 9 --repeats 2 --out local-runs/q8-rows.json
```

Use `--compare-q8-one avx2` on AVX2-only machines. The queue comparison requires at least two workers and a matrix large enough to activate the chosen limit. To isolate the two AVX2 products use `--only-avx2 --compare-q8-avx2` instead of the two queue options. Run `check-kquants --q8-one` or `LLMCPU_VNNI=0 check-kquants --q8-avx2` for model-free checks.
