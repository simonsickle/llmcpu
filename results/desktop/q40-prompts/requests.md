# Warm CPU requests on mapped Q4_0 models

Three CPU workers on logical CPUs 0, 2 and 4 of an AMD EPYC 9V74 Linux VM ran each model with the original GGUF layout, a 4,096-token context and zero GPU layers. The server processed an untimed four-token input before the timed uncached requests. Each timed request generated 16 tokens. The code prompt asks for a Python function merging two sorted iterables. The 256-token prompt contains query logs.

Values show the median with the prompt kernel disabled → enabled. The ratio is the median of eight within-round comparisons. Values above 1× favor the enabled kernel. Parentheses count strict wins. Launch order and case order alternate. Each pair uses the same case order.

## Warm request latency

Times are in milliseconds. Prompt time comes from the server. The client timestamps the first token and request completion. These hot timings exclude process launch and warmup.

| Model | ISA | Input | Prompt | Ratio | First token | Ratio | Complete | Ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 135M | AVX2 | Code (22) | 57.90 → 51.57 | 1.151× (6/8) | 59.23 → 52.56 | 1.217× (6/8) | 154.19 → 149.67 | 0.974× (3/8) |
| SmolLM2 135M | AVX2 | 256 | 617.78 → 436.92 | 1.448× (8/8) | 618.68 → 438.08 | 1.454× (8/8) | 757.59 → 553.53 | 1.369× (8/8) |
| SmolLM2 135M | 256-bit VNNI | Code (22) | 67.44 → 40.53 | 1.560× (8/8) | 68.35 → 42.67 | 1.502× (8/8) | 185.87 → 131.94 | 1.125× (6/8) |
| SmolLM2 135M | 256-bit VNNI | 256 | 677.97 → 416.47 | 1.731× (8/8) | 680.97 → 417.93 | 1.727× (8/8) | 828.42 → 598.38 | 1.566× (8/8) |
| Qwen2.5 1.5B | AVX2 | Code (19) | 476.95 → 321.73 | 1.509× (6/8) | 478.23 → 323.09 | 1.491× (6/8) | 1084.53 → 926.07 | 1.208× (7/8) |
| Qwen2.5 1.5B | AVX2 | 256 | 5664.85 → 4181.78 | 1.499× (8/8) | 5667.20 → 4184.39 | 1.500× (8/8) | 6328.23 → 4809.92 | 1.449× (8/8) |
| Qwen2.5 1.5B | 256-bit VNNI | Code (19) | 516.79 → 323.60 | 1.550× (8/8) | 519.90 → 324.77 | 1.547× (8/8) | 1225.95 → 961.86 | 1.203× (7/8) |
| Qwen2.5 1.5B | 256-bit VNNI | 256 | 6122.99 → 3305.44 | 1.838× (8/8) | 6127.66 → 3310.22 | 1.838× (8/8) | 6825.26 → 3962.24 | 1.669× (8/8) |

For the 256-token input, the new kernel improved time to first token and time to completion in **all 32 pairs**. In the short code task, SmolLM2 on AVX2 finished earlier only three times in eight pairs. The two completion medians there look favorable in isolation, but the median of paired ratios was 0.974×. For Qwen the code task finished earlier in seven of eight pairs at each instruction width.

## Generation controls

The same mapped Q4_0 single-token product ran on both sides. The rate includes 15 decode steps after the first token. Its ratio uses enabled / disabled throughput. The longest gap column shows the median of each request’s maximum inter-token delay. Variation here can affect completion time independently of the prompt path.

| Model | ISA | Input | Tokens/s | Ratio | Longest gap (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| SmolLM2 135M | AVX2 | Code (22) | 155.22 → 156.93 | 0.949× (1/8) | 10.56 → 11.29 |
| SmolLM2 135M | AVX2 | 256 | 112.99 → 120.73 | 1.068× (6/8) | 14.46 → 11.09 |
| SmolLM2 135M | 256-bit VNNI | Code (22) | 136.46 → 167.65 | 1.067× (5/8) | 15.04 → 11.84 |
| SmolLM2 135M | 256-bit VNNI | 256 | 97.27 → 97.30 | 1.235× (5/8) | 17.24 → 25.41 |
| Qwen2.5 1.5B | AVX2 | Code (19) | 24.32 → 24.89 | 1.080× (5/8) | 53.20 → 47.20 |
| Qwen2.5 1.5B | AVX2 | 256 | 21.92 → 23.42 | 1.103× (5/8) | 60.99 → 54.69 |
| Qwen2.5 1.5B | 256-bit VNNI | Code (19) | 24.03 → 23.67 | 0.954× (3/8) | 57.62 → 54.43 |
| Qwen2.5 1.5B | 256-bit VNNI | 256 | 22.38 → 21.32 | 0.954× (2/8) | 67.49 → 104.67 |

## Launch controls

Server setup time in seconds includes process launch and model loading through readiness. The warmup request follows readiness.

| Model | ISA | Setup (s) |
| --- | --- | ---: |
| SmolLM2 135M | AVX2 | 0.20 → 0.23 |
| SmolLM2 135M | 256-bit VNNI | 0.25 → 0.21 |
| Qwen2.5 1.5B | AVX2 | 0.25 → 0.20 |
| Qwen2.5 1.5B | 256-bit VNNI | 0.20 → 0.22 |

## Validation

For every model, the input-ID, delivered-token and text digests match across both CPU modes and the [published mapped 16-token responses](../weight-layouts.md). Both instruction widths also agree on the four-token warmup. The runner compares all server-side delivery IDs with the streamed IDs, then retains one shared signature per case. The archived files cannot reconstruct the original streams.

The same release server ran the on and off arms. The AVX2 arm disables VNNI. The 256-bit VNNI arm uses AVX-512VL on this machine. The eight-token minimum excludes the warmup. Product traces cover the server lifetime and do not count individual calls. The one-round boundary checks contribute no timing observations.

Server SHA-256 `ccf52830edae3836f43ab9aa5b38f1d2f729488486fbe24c335a043ea06eaf7d`.

## Reproduce

Use the [desktop build and model setup](README.md#reproduce). Run the following on a machine with AVX-512VL and VNNI. On AVX2-only machines, use just the `q40-avx2` case. Adjust the mask and core numbers to match your system.

~~~sh
for model in smollm2-135m-q4-0 qwen2.5-1.5b-q4-0; do
    for kernel in q40-avx2 q40-vnni256; do
        taskset -c 0,2,4 python3 scripts/bench_kernel_requests.py \
            --model "$model" --kernel "$kernel" --current build/linux/bin \
            --threads 3 --mask 0x15 --warmup 4 --steps 16 \
            --inputs code 256 --rounds 8 \
            --out "local-runs/requests-$kernel-$model.json"
    done
done
~~~

The [request benchmark](../../../scripts/bench_kernel_requests.py) starts a separate server for each arm. Only the control arm sets `LLMCPU_Q40_PROMPT_256=0`. A four-token prompt warms the model without exercising either new prompt kernel. The timed requests include tokenization, use a fixed number of outputs and disable prompt caching.

* SmolLM2 135M raw records for [AVX2](request-smol-avx2.json) and [256-bit VNNI](request-smol-vnni256.json)
* Qwen2.5 1.5B raw records for [AVX2](request-qwen-avx2.json) and [256-bit VNNI](request-qwen-vnni256.json)
