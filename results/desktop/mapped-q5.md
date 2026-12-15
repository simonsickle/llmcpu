# Direct CPU inference with Q5_K_M models

The new CPU kernels process Q5_K weights directly from the GGUF. The same download works on x86-64 CPUs with AVX2, FMA and F16C, including machines with AVX-512 VNNI. The implementation leaves weights in their original five-bit representation and needs no extra model file.

On three workers, AVX-512 processed prompts **1.90× faster on Danube3 500M** and **1.79× faster on Qwen2.5 1.5B** than the same build with the new Q5_K kernels disabled. Against native llama.cpp, the prompt gains were **1.17× and 1.19×**. Generation showed smaller, less consistent gains.

## Throughput

Each rate is the median in tokens per second. Each **gain** compares the path to a second run of the same binary with just the Q5_K kernels disabled. The last column compares full-width AVX-512 with a separate native llama.cpp b13171 build. Ratios are medians of paired ratios. Parentheses count rounds won.

### Processing 128 prompt tokens

| Model | AVX2 | Gain | 256-bit VNNI | Gain | AVX-512 | Gain | Native | AVX-512 / native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Danube3 500M](mapped-q5/danube.json) | 418.41 | 1.50× (8/8) | 510.97 | 1.80× (8/8) | 574.12 | 1.90× (8/8) | 507.13 | 1.17× (7/8) |
| [Qwen2.5 1.5B](mapped-q5/qwen.json) | 137.25 | 1.53× (8/8) | 156.36 | 1.56× (8/8) | 183.63 | 1.79× (8/8) | 152.52 | 1.19× (8/8) |

### Generating 24 tokens

| Model | AVX2 | Gain | 256-bit VNNI | Gain | AVX-512 | Gain | Native | AVX-512 / native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Danube3 500M](mapped-q5/danube.json) | 71.89 | 1.26× (8/8) | 72.12 | 1.22× (6/8) | 68.00 | 1.03× (4/8) | 59.99 | 1.08× (5/8) |
| [Qwen2.5 1.5B](mapped-q5/qwen.json) | 21.80 | 1.12× (7/8) | 20.56 | 1.04× (6/8) | 21.68 | 1.10× (6/8) | 19.52 | 1.13× (6/8) |

Full-width AVX-512 led on prompts in both models. During generation, 256-bit VNNI had the highest median for Danube3, and AVX2 narrowly led on Qwen2.5. The AVX-512 gain over the Danube3 control was only 1.03× with four wins in eight rounds. Use the separate prompt and generation measurements to choose settings for your workload.

The test machine was a shared AMD EPYC 9V74 Linux VM with 16 GiB RAM, a four-CPU quota and three pinned workers. The 256-bit runs used AVX-512VL. The host lacks VEX AVX-VNNI. Disabling VNNI on this processor isolates the AVX2 implementation while retaining the same memory system. These results describe one host. No GPU participated.

Each round rotates eight modes through successive launch positions. Each fresh `llama-bench` process warms up both workloads, then measures each twice. We take the median rate within each round before comparing rounds. The inputs are synthetic token IDs. Loading, text tokenization, sampling and serving overhead are excluded. The native timing control used `GGML_NATIVE=ON`. The CPU score reference used the same portable build options as the desktop runtime.

### Earlier run

A separate eight-round experiment preceded the directed-rounding correction below. Both runs used the ordinary round-to-nearest mode. In the earlier run, AVX-512 improved prompt processing by 2.15× on [Danube3](mapped-q5/first-danube.json) and 1.97× on [Qwen2.5](mapped-q5/first-qwen.json) against the same build with Q5_K disabled. Both generation ratios were 1.11×. The [Danube3](mapped-q5/first-repack-danube.json) and [Qwen2.5](mapped-q5/first-repack-qwen.json) checks with ordinary loading produced the same score hashes. The JSON files retain the individual measurements, execution order, binary digests and model digests for each experiment.

## What the kernels do

The two publisher files combine Q5_K and Q6_K matrices. Danube3 has 97 Q5_K and 17 Q6_K matrices. Qwen2.5 has 169 and 29 respectively. The controls keep Q6_K and Q8_K activation conversion unchanged, so the measured gains include time spent outside the five-bit kernels.

- [Single-token generation](../../src/desktop/q5raw.inc) decodes the extra plane containing the high bit of each weight. On AVX-512, one broadcast supplies those bits to four pairs of weight groups. Short batches can reuse decoded weights for up to eight tokens. A one-time probe checks how the linked GGML dot rounds its minimum correction. An unknown result retains the linked dot.
- [Prompt tiles](../../src/desktop/fold4.cpp) reuse the Q4_K scheduling, scratch space and activation layout. The AVX2 kernel widens the partial sums every eight products, keeping the largest possible magnitude at 8 × 31 × 128 = 31,744 before widening. VNNI accumulates into 32-bit lanes. The routed tests keep the expert choices and write back to the original token positions.
- **Signed zero** matters when comparing the exact floating-point bits. Under downward rounding, GGML's software conversion of a positive half-precision zero produces negative zero. Subtracting positive zero after hardware conversion reproduces this while leaving all nonzero finite half values unchanged. The [regression test](mapped-q5/rounding.txt) first reproduced the discrepancy for all three Q4_K, Q5_K and Q6_K tiled loaders on each CPU path. The corrected loaders passed all four rounding modes.

## Output checks

Before timing, each CPU mode had to match the unmodified b13171 checker for all 456 positions in batches of 1, 3, 4, 7, 8, 17, 32, 128 and 256. Input IDs, winning IDs and all vocabulary scores matched bit for bit. There were **83,874,816 scores** across the two models. This count covers each position once. Separate [Danube3](mapped-q5/repack-danube.json) and [Qwen2.5](mapped-q5/repack-qwen.json) checks with repacking enabled also matched the [initial baselines](../../DESKTOP.md#smaller-ggufs). On this x86 build these Q5_K matrices remain in their original layout either way.

The [benchmark script](../../scripts/bench_avx512.py) requires actual single-position and tiled product traces for the selected instruction set in each Q5_K trial. Each disabled control must show the stock dot and no optimized Q5_K products. The separate native build contributes timings only.

## Reproduce

Build the [desktop runtime](../../DESKTOP.md#linux-x86-64) and [two comparison builds](mxfp4.md#reproduce). Choose three available CPUs on distinct physical cores and update both masks if necessary. Each report needs an unused output path.

```sh
for model in danube3-0.5b-q5 qwen2.5-1.5b-q5; do
    python3 scripts/fetch_desktop.py "$model"
    taskset -c 0,2,4 python3 scripts/bench_avx512.py "$model" \
      --reference-dir build/upstream/bin --native-dir build/native/bin \
      --no-repack --include-avx2 --compare-q5 --threads 3 --mask 0x15 \
      --prompt 128 --generate 24 --rounds 8 --repeats 2 \
      --out "local-runs/$model.json"
done
```

On an AVX2-only host, replace `--include-avx2` with `--only-avx2` and omit `--rounds 8` for one complete rotation. To run only the score checks with the default weight layout, omit `--native-dir` and `--no-repack` and add `--check-only`.
