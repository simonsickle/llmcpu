# Q5_0 prompts on AVX2 and 256-bit VNNI

On SmolLM2 135M with a 128-token prompt and 16 output tokens, warm requests finished **1.28× faster on AVX2** and **1.21× faster with 256-bit VNNI**. Time to the first token improved by 1.40× and 1.38× respectively. The eight-token result with VNNI was essentially even.

Use the mapped GGUF with the [desktop runtime](../../../DESKTOP.md#linux-x86-64).

~~~sh
python3 scripts/fetch_desktop.py smollm2-135m
python3 scripts/local.py smollm2-135m "How does a CPU cache work?" --weights mapped --ctx 2048 --steps 64
~~~

The name of this GGUF includes Q4_K_M, but 166 of its matrices use Q5_0. The new default applies to eligible dense Q5_0 matrices when using AVX2 or the 256-bit AVX-512VL setting. Machines with full AVX-512 VNNI still use the [existing wide path](../mapped-q40.md). Processors that have only VEX-encoded AVX-VNNI keep the earlier path by default. They can opt in with `LLMCPU_Q50_PROMPT_256=1`. No VEX-only machine was available to measure.

The tests used an AMD EPYC 9V74 Linux VM with three workers pinned to logical CPUs 0, 2 and 4 and zero GPU layers. VNNI was disabled for the AVX2 tests. The 256-bit VNNI arm used the EVEX encoding. All comparisons used the original mapped weights. The off arm sets `LLMCPU_Q50_PROMPT_256=0` and the default arm leaves it unset. The mapped single-token kernel stays on in both arms.

## Warm text requests

Each pair started two local servers in alternating order. Each server processed an untimed four-token input, then four text requests with prompt caching disabled. Each generated 16 tokens. The server measured prompt evaluation. The client measured time to first token and total request time, including tokenization. These times exclude model startup.

The timing columns show separate medians with the prompt kernel disabled → enabled. Ratios are medians of the disabled time divided by the enabled time **within each round**. A ratio above 1 favors the new kernel. Parentheses count strict wins. Decode uses the inverse comparison of token rates. The seven-token control is too short to use the new kernel on either side.

| ISA | Input | Prompt speedup | First token (ms) | Speedup | Complete (ms) | Speedup | Decode rate ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [AVX2](request-avx2.json) | 7 | 0.965× (5/12) | 25.04 → 25.84 | 0.970× (5/12) | 140.44 → 130.43 | 1.069× (9/12) | 1.098× (10/12) |
| [AVX2](request-avx2.json) | 8 | 1.377× (11/12) | 28.22 → 21.84 | 1.363× (11/12) | 128.43 → 123.57 | 1.112× (7/12) | 1.022× (7/12) |
| [AVX2](request-avx2.json) | 29 | 1.284× (10/12) | 75.52 → 60.18 | 1.229× (10/12) | 179.57 → 165.98 | 1.065× (8/12) | 0.965× (3/12) |
| [AVX2](request-avx2.json) | 128 | 1.403× (12/12) | 296.13 → 208.17 | 1.401× (12/12) | 416.35 → 325.42 | 1.277× (11/12) | 1.051× (8/12) |
| [256-bit VNNI](request-vnni256.json) | 7 | 0.985× (6/12) | 19.03 → 17.93 | 0.985× (6/12) | 110.39 → 108.46 | 0.981× (5/12) | 0.999× (6/12) |
| [256-bit VNNI](request-vnni256.json) | 8 | 0.976× (5/12) | 17.96 → 19.11 | 0.954× (4/12) | 112.39 → 112.25 | 1.003× (6/12) | 0.992× (6/12) |
| [256-bit VNNI](request-vnni256.json) | 29 | 1.135× (9/12) | 49.27 → 42.28 | 1.132× (8/12) | 140.56 → 133.81 | 1.020× (8/12) | 1.025× (6/12) |
| [256-bit VNNI](request-vnni256.json) | 128 | 1.386× (9/12) | 185.88 → 139.11 | 1.384× (9/12) | 305.43 → 241.22 | 1.209× (9/12) | 1.052× (7/12) |

The seven-token AVX2 control varied by about 7% in total time despite following the same path. The 29-token VNNI result shows why timing a full request helps. Its first token arrived 1.13× faster, while the full request improved by only 1.02×. There is no new generation kernel in this change.

The [request driver](../../../scripts/bench_kernel_requests.py) verifies input IDs, generated IDs, delivery traces and text hashes. The two instruction widths produced identical answers. The JSON records retain shared hashes after the comparisons. Kernel markers cover a whole process and cannot give a per-request count.

## Model throughput

The [benchmark](../../../scripts/bench_avx512.py) warms the model and measures two repetitions each of synthetic prompt processing and 16-step generation. Each of ten rounds rotates all five modes. The throughput columns show the median of the per-launch median rates, in tokens/s. Speedups use paired rates, so they can differ from the ratio of the displayed medians. Stock disables all custom CPU kernels in the same binary.

| Input | ISA | Off | On | On / off | Stock | On / stock | Decode off | Decode on | Decode on / off |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [8](prompt-8.json) | AVX2 | 315.03 | 484.47 | 1.615× (10/10) | 274.70 | 1.804× (10/10) | 171.21 | 195.14 | 0.987× (4/10) |
| [8](prompt-8.json) | 256-bit VNNI | 500.67 | 513.18 | 0.999× (5/10) | 274.70 | 1.831× (10/10) | 180.45 | 188.25 | 0.954× (5/10) |
| [29](prompt-29.json) | AVX2 | 403.54 | 520.41 | 1.318× (9/10) | 387.41 | 1.379× (9/10) | 166.21 | 159.77 | 0.907× (3/10) |
| [29](prompt-29.json) | 256-bit VNNI | 598.08 | 683.79 | 1.151× (9/10) | 387.41 | 1.752× (10/10) | 177.70 | 182.00 | 0.984× (4/10) |
| [128](prompt-128.json) | AVX2 | 457.37 | 720.13 | 1.649× (10/10) | 450.23 | 1.521× (10/10) | 170.23 | 163.77 | 0.932× (3/10) |
| [128](prompt-128.json) | 256-bit VNNI | 749.47 | 858.20 | 1.268× (7/10) | 450.23 | 1.967× (10/10) | 180.93 | 159.87 | 0.933× (3/10) |

Generation is a control for changes in system load. The six paired generation ratios were all below 1, ranging from 0.907× to 0.987×. The 128-token prompt tests showed about 0.93× on both paths. In the separate server tests with eligible prompts, the decode ratios ranged from 0.965× to 1.052×. The prompt optimization does not run in the single-token generation test. The full-request measurements above include the time to generate the rest of the answer.

For [128 output tokens](../q50-replay/README.md), the first token still arrived 1.41× faster on AVX2 and 1.37× faster on AVX-512VL. The paired completion ratios were 1.01× and 1.21× respectively. Each server also answered the same seven-token request before and after the long prompt. The controls varied enough that the study found no consistent effect on later generation speed.

### Exactness and dispatch

At each of **456 positions**, all modes matched the independent llama.cpp b13171 checker on input IDs, winning IDs and all **22,413,312 FP32 scores**. The reference score digest was `3c5d7d9ab343bb4d00be55ca32904be0bc912f029c6e19bfdc469104eb498cf0`. This count uses each position once.

The [launch controls](launch-controls.json) record the relevant environment settings passed to the child processes in a separate untimed check. They verify that the default benchmark and server paths run without a positive override. The [Q5_0](check-q50.json) and [Q4_0](check-q40.json) checks also exercise the earlier product controls across AVX2, 256-bit VNNI and full-width AVX-512. The Q4_0-only file has its own reference digest.

## Kernel design

A Q5_0 block stores 32 weights in 22 bytes. A two-byte scale precedes four bytes of high bits and sixteen bytes of nibbles. The [assembly](../../../src/desktop/kquants.S) reconstructs the weights in registers. Multiple input columns share that work. The [dispatcher](../../../src/desktop/matrix.cpp) checks for dense mapped weights, converted Q8_0 activations, at least eight prompt positions, at least 16 rows per worker and 8–512 blocks per row.

* **AVX2** multiplies unsigned codes by signed activation bytes and subtracts 16 times the activation sum for each quartet. The largest possible two-product magnitude is 7,936, so the signed 16-bit intermediate does not saturate.
* **VNNI** shifts the activation codes by 128 and subtracts 128 times the signed weight sum. On AVX-512VL the [three-row by eight-column tile](../../../src/desktop/kquants_vl.S) uses 24 vector accumulators and can reuse unpacked weights across groups.
* **Fallbacks** preserve the upstream behavior for an activation byte of −128, which can wrap during signed negation. The [input preparation](../../../src/desktop/q40raw.inc) checks before storing results. If the linked single-row dot differs from the matrix routine for this case, the entire matrix goes to that matrix routine before any worker starts writing.

The accepted path preserves the reference order of scale multiplication, FP32 fused multiply-adds and final additions. Tests covered padded pitches, guarded output, signed extremes, cancellation and all four rounding directions. The AVX2 path also ran on an emulated Haswell. The Windows checks covered COFF assembly, cross-compilation and nonvolatile register preservation through an ABI bridge on Linux. Native Windows execution remains unmeasured.

## Development measurements

The earlier build explicitly enabled the new kernel in the on arm. Its timings include all rounds, including the mixed results for short requests. The release comparisons above used a separately built default-on binary.

### Opt-in model pilot

| Input | ISA | Off | On | On / off | Stock | On / stock | Decode off | Decode on | Decode on / off |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [8](pilot-8.json) | AVX2 | 302.49 | 407.32 | 1.384× (10/10) | 262.49 | 1.621× (10/10) | 160.38 | 147.39 | 0.902× (2/10) |
| [8](pilot-8.json) | 256-bit VNNI | 413.92 | 458.12 | 1.183× (8/10) | 262.49 | 1.779× (10/10) | 159.39 | 156.26 | 0.908× (3/10) |
| [29](pilot-29.json) | AVX2 | 410.96 | 557.58 | 1.383× (9/10) | 406.71 | 1.341× (10/10) | 164.31 | 176.08 | 1.010× (5/10) |
| [29](pilot-29.json) | 256-bit VNNI | 593.08 | 698.32 | 1.113× (6/10) | 406.71 | 1.782× (9/10) | 184.45 | 188.28 | 0.985× (5/10) |
| [128](pilot-128.json) | AVX2 | 509.98 | 704.25 | 1.365× (9/10) | 472.24 | 1.533× (9/10) | 178.10 | 200.49 | 0.948× (4/10) |
| [128](pilot-128.json) | 256-bit VNNI | 811.36 | 971.08 | 1.342× (9/10) | 472.24 | 2.113× (10/10) | 197.69 | 197.49 | 0.955× (3/10) |

### Opt-in server pilot

| ISA | Input | Prompt speedup | First token (ms) | Speedup | Complete (ms) | Speedup | Decode rate ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [AVX2](pilot-request-avx2.json) | 8 | 1.190× (4/6) | 17.65 → 20.07 | 1.172× (4/6) | 93.83 → 128.40 | 0.808× (2/6) | 0.744× (1/6) |
| [AVX2](pilot-request-avx2.json) | 29 | 1.376× (6/6) | 67.21 → 52.22 | 1.375× (6/6) | 152.86 → 142.41 | 1.068× (5/6) | 0.939× (1/6) |
| [AVX2](pilot-request-avx2.json) | 128 | 1.178× (6/6) | 224.25 → 205.44 | 1.176× (6/6) | 315.77 → 315.02 | 1.036× (4/6) | 0.778× (2/6) |
| [256-bit VNNI](pilot-request-vnni256.json) | 8 | 0.834× (3/6) | 18.31 → 20.87 | 0.872× (3/6) | 106.23 → 128.52 | 0.987× (3/6) | 1.033× (4/6) |
| [256-bit VNNI](pilot-request-vnni256.json) | 29 | 0.986× (3/6) | 50.12 → 48.55 | 0.982× (3/6) | 138.59 → 159.13 | 0.842× (2/6) | 0.907× (2/6) |
| [256-bit VNNI](pilot-request-vnni256.json) | 128 | 1.411× (5/6) | 203.18 → 142.33 | 1.408× (5/6) | 334.59 → 250.45 | 1.291× (5/6) | 0.988× (3/6) |

### Isolated GGML graphs

The graph trials used five representative matrix shapes and 8, 16, 32, 128 or 256 columns. Two sweeps measured six paired rounds per shape. Outputs were checked byte for byte and each worker's CPU was checked against the selected mask. The AVX2 predecessor used the linked SGEMM routine. With 256-bit VNNI, the grouped rows path is the closer control. Speedup is the median of the 25 per-shape median time ratios. The minimum and maximum are over these same 25 medians.

| Workers | ISA | Control | Paired speedup | Shapes faster | Minimum | Maximum |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| [1](graphs-1.json) | AVX2 | SGEMM | 1.488× | 25/25 | 1.373× | 1.657× |
| [1](graphs-1.json) | 256-bit VNNI | Grouped VNNI | 1.457× | 25/25 | 1.012× | 2.148× |
| [1](graphs-1.json) | 256-bit VNNI | SGEMM | 2.476× | 25/25 | 1.778× | 2.760× |
| [3](graphs-3.json) | AVX2 | SGEMM | 1.464× | 25/25 | 1.113× | 1.577× |
| [3](graphs-3.json) | 256-bit VNNI | Grouped VNNI | 1.415× | 23/25 | 0.961× | 2.061× |
| [3](graphs-3.json) | 256-bit VNNI | SGEMM | 2.172× | 25/25 | 1.254× | 2.597× |

## Reproduce the default comparisons

Build the [desktop tools](../../../DESKTOP.md#linux-x86-64) and the [independent b13171 checker](../mxfp4.md#reproduce). Adjust the mask and core numbers to the host. On AVX2-only hardware use `--only-avx2` with six or twelve rounds for the three-mode rotation, and use only `q50-avx2` in the request loop.

~~~sh
for n in 8 29 128; do
    taskset -c 0,2,4 python3 scripts/bench_avx512.py smollm2-135m \
        --bin-dir build/linux/bin --reference-dir build/upstream/bin \
        --threads 3 --mask 0x15 --no-repack --compare-q50-prompt \
        --prompt "$n" --generate 16 --rounds 10 --repeats 2 \
        --out "local-runs/q50-prompt-$n.json"
done
for kernel in q50-avx2 q50-vnni256; do
    taskset -c 0,2,4 python3 scripts/bench_kernel_requests.py \
        --model smollm2-135m --kernel "$kernel" --current build/linux/bin \
        --threads 3 --mask 0x15 --warmup 4 --steps 16 \
        --inputs 7 8 29 128 --rounds 12 \
        --out "local-runs/q50-requests-$kernel.json"
done
LLMCPU_VNNI=0 build/linux/bin/check-kquants --q50-prompt256
LLMCPU_AVX512=256 build/linux/bin/check-kquants --q50-prompt256
~~~
