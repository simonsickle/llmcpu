# CPU inference from an ordinary Q4_K GGUF

Use `--weights mapped` to work directly from a GGUF without first rearranging its matrices in RAM. On an AMD EPYC 9V74 with three workers, the new kernels nearly doubled prompt throughput on Granite MoE and improved it by 81% on Qwen2.5 1.5B compared with the earlier mapped build. Both gains held in every round. Generation improved on Qwen and regressed on Granite. The fastest choice varied with the model and the phase of inference.

In a later [Granite generation experiment](granite-routing/table.md), three CPU workers divided the rows of eight selected experts into ten pieces. The mapped schedule won 10 of 12 pairs over the standard mapping and the repacked schedule won 9 of 12 against its own baseline. The measurement covers a fixed 16-token continuation after prefill.

The [server follow-up](granite-routing/model/README.md) tests `LLMCPU_GRANITE_ROWS=1` on both layouts, with a separate upstream reference for each. [Usage and limitations](../../DESKTOP.md#granite-on-three-avx-512-workers) include the required worker count and results for first-token latency.

## Full-model results

Each entry is the median in tokens per second. Each process warmed up before a 128-token prompt test and a separate 32-token generation test. These are synthetic throughput measurements in `llama-bench`. They exclude model loading, real prompt tokenization and sampling.

- **Stock** uses the original kernels linked into the same CPU build. **Native** is the separate, host-optimized llama.cpp b13171 timing control.
- **AVX2** disables VNNI. **256** uses the 256-bit VNNI kernels via AVX-512VL. **512** allows the full-width kernels. The VM exposes AVX-512 VNNI and lacks VEX AVX-VNNI.
- **Prior** is the AVX-512 development binary before the raw Q4_K and Q8_K changes. Each JSON record identifies the measured binaries and GGUF by SHA-256.
- **512 / native** is the median speed ratio within each round. Differences in round-to-round load can make it differ from the ratio of the two medians. The last column counts rounds won by the 512 setting against native.

### Prompt processing

| Model and layout | Stock | AVX2 | 256 | 512 | Prior | Native | 512 / native | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Granite MoE, mapped](mapped-q4/mapped-granite-moe.json) | 215.94 | 294.51 | 334.06 | 435.25 | 227.45 | 324.04 | 1.40× | 6/6 |
| [Qwen2.5 1.5B, mapped](mapped-q4/mapped-qwen2.5-1.5b.json) | 81.05 | 143.09 | 143.80 | 176.53 | 102.00 | 162.65 | 1.09× | 4/6 |
| [Danube3 500M, mapped](mapped-q4/small-danube3-0.5b-direct.json) | 272.00 | 421.90 | 432.40 | 560.47 | — | 537.14 | 0.99× | 2/5 |
| [Danube3 500M, repacked](mapped-q4/small-danube3-0.5b-packed.json) | 250.64 | 399.97 | 486.59 | 568.14 | — | 351.30 | 1.62× | 5/5 |
| [SmolLM2 135M, mapped](mapped-q4/small-smollm2-135m-direct.json) | 457.50 | 535.83 | 789.63 | 949.08 | — | 658.35 | 1.54× | 5/5 |
| [SmolLM2 135M, repacked](mapped-q4/small-smollm2-135m-packed.json) | 426.21 | 444.19 | 662.99 | 777.63 | — | 596.22 | 1.28× | 5/5 |

### Generation

| Model and layout | Stock | AVX2 | 256 | 512 | Prior | Native | 512 / native | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Granite MoE, mapped | 54.27 | 61.97 | 69.76 | 67.97 | 71.19 | 66.94 | 1.02× | 4/6 |
| Qwen2.5 1.5B, mapped | 19.97 | 20.91 | 22.68 | 21.80 | 21.43 | 21.21 | 1.04× | 4/6 |
| Danube3 500M, mapped | 67.35 | 69.36 | 73.11 | 78.37 | — | 74.17 | 1.12× | 4/5 |
| Danube3 500M, repacked | 87.36 | 92.77 | 90.53 | 93.67 | — | 99.10 | 0.97× | 1/5 |
| SmolLM2 135M, mapped | 124.30 | 129.98 | 148.24 | 205.54 | — | 126.10 | 1.49× | 5/5 |
| SmolLM2 135M, repacked | 123.70 | 123.97 | 119.53 | 185.83 | — | 124.43 | 1.47× | 5/5 |

Granite's paired ratios against the prior binary were 1.99× on prompts and 0.95× during generation. Qwen2.5's were 1.81× and 1.04×. Each paired comparison used a fixed file and layout. The two Llama-family files have different mixes of operations. SmolLM2 uses 166 Q5_0 matrices and only 16 Q4_K matrices. Danube3 has 97 Q4_K matrices. The whole-model numbers include other optimized operators as well.

On a CPU without VNNI, the AVX2 path can also share inputs across multiple rows. In these mapped tests, AVX2 prompt speedups over stock were 1.70× on Qwen2.5 and 1.51× on Danube3. Disabling instructions on an EPYC does not simulate the memory system of a laptop. These figures come from one shared Linux VM with a four-CPU quota and 16 GiB RAM. No GPU participated.

## What changed

1. [Q4_K prompt tiles](../../src/desktop/fold4.cpp) use GGML's own batch threshold, barrier and 512 KiB worker slot. The [AVX-512 loop](../../src/desktop/fold4_512.inc) transposes 16 inputs at a time and applies eight rows of unpacked weights. A separate [AVX2 and 256-bit VNNI implementation](../../src/desktop/fold4_256.inc) uses the same FP32 order. The routed versions gather selected inputs and scatter outputs back to their original slots. They retain GGML's expert selection and per-worker row ranges.
2. [Single-position products](../../src/desktop/q4raw_512.inc) preserve the two different floating-point reductions for the Q4_K product and minimum. The [short-batch kernel](../../src/desktop/q4rows_512.inc) can reuse row data across up to eight input positions. Ordered verification still uses the single-position reduction even when the prompt path would normally use tiles.
3. [Activation conversion](../../src/desktop/q8k_quant.inc) finds the signed peak in each block of 256 floats, uses the sign of the earliest equal-magnitude peak, converts the codes and computes the 16 block sums. It keeps the original behavior for an all-zero block. Tiny or nonfinite peaks and unsupported rounding settings go to the reference. A one-time check detects incompatible contraction of the reference multiply and round. The stored GGUF stays unchanged.

### Isolating conversion cost

The single-worker test alternated stock and optimized order eight times for each of eight shapes. The timing unit is nanoseconds per 256 floats. Each measurement below used 128 rows of width 4,096 on CPU 0. The stock time was measured again in each process. Every output byte was checked.

| Setting | Stock | Selected | Median paired gain |
|---|---:|---:|---:|
| [AVX-512](mapped-q4/quant-1.txt) | 395.54 | 32.45 | 12.56× |
| [AVX2](mapped-q4/quant-256.txt) | 503.71 | 54.99 | 10.77× |
| [Disabled control](mapped-q4/quant-0.txt) | 439.44 | 463.93 | 0.99× |

The test executable SHA-256 was `c11361083d618ac1ea565fc198662b2834b0e174da1bad97530f4a2b2266dd72`. Each log starts with the actual dispatch. The conversion accounts for a fraction of a full model's work.

## Checking the outputs

The six runs compared **165,708,120 FP32 scores per path** against an independently compiled, unmodified b13171 CPU reference. For each layout the stock, AVX2, 256-bit VNNI and AVX-512 streams matched bit for bit on 456 positions. The two prior-build comparisons matched too. Each record includes hashes for the input IDs, top tokens and every score. Native timing has its own arithmetic and is excluded from this equality claim.

A [clean build](mapped-q4/verified) checked **197,985,624 scores** on the original GGUF layout across these four models and Qwen3 4B. The four earlier score hashes matched. All five passed the stricter AVX2, 256-bit VNNI and AVX-512 dispatch checks. These totals overlap with the timed runs above.

The [single-worker checks](mapped-q4/one-worker) used an earlier development binary and matched the three-worker hashes for the same 74,010,624 scores on Danube3 and SmolLM2. Switching between mapping and repacking changed the top-token hashes on both files, including in the independent control. Keep the same layout throughout a parity comparison. Repacking can change the order of additions.

## Reproduce on Linux

Build the [desktop runtime](../../DESKTOP.md#linux-x86-64) and the [two comparison backends](mxfp4.md#reproduce). Set the affinity list and mask to the same three available CPUs. The harness gives each binary an equal turn in every position. For a comparison with a saved older AVX-512 build, add `--previous-avx512-dir PATH` to the first loop.

```sh
python3 scripts/fetch_desktop.py granite-moe qwen2.5-1.5b danube3-0.5b smollm2-135m qwen3-4b
for model in granite-moe qwen2.5-1.5b danube3-0.5b smollm2-135m qwen3-4b; do
    taskset -c 0,2,4 python3 scripts/bench_avx512.py "$model" --threads 3 --include-avx2 --no-repack \
        --reference-dir build/upstream/bin --check-only --out "local-runs/checked-$model.json"
done
common="--threads 3 --mask 0x15 --include-avx2 --reference-dir build/upstream/bin --native-dir build/native/bin"
for model in granite-moe qwen2.5-1.5b; do
    taskset -c 0,2,4 python3 scripts/bench_avx512.py "$model" $common --no-repack \
        --repeats 2 --out "local-runs/mapped-$model.json"
done
for model in danube3-0.5b smollm2-135m; do
    taskset -c 0,2,4 python3 scripts/bench_avx512.py "$model" $common --no-repack \
        --repeats 3 --out "local-runs/small-$model-direct.json"
    taskset -c 0,2,4 python3 scripts/bench_avx512.py "$model" $common \
        --repeats 3 --out "local-runs/small-$model-packed.json"
done
build/linux/bin/check-kquants --raw-q4
for value in 1 256 0; do
    LLMCPU_TRACE=1 LLMCPU_Q8K_QUANT="$value" taskset -c 0 build/linux/bin/check-kquants --q8k-quant
done
```

The [runner](../../scripts/bench_avx512.py) verifies model and binary identities, layout, CPU settings, workload and timings. The first two measurements predate stricter trace checks that now require both a tiled prompt product and a single-position Q4_K operation for mapped comparisons with `--include-avx2`. The Qwen2.5 AVX2 log originally retained the tiled dispatch only.
