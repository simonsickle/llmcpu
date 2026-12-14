# Shorter assembly loops for low-bit matrix products

This comparison isolates three changes in the [assembly](../../src/desktop/kquants.S). The later build changes the order of integer operations in the Q4_K minimum correction, reuses shuffled scale fields and converts signed Q5_0 and Q8_0 dot products using a fixed mantissa offset. The final floating-point reductions keep their original lane order. Both builds disable diagonal packing and the two-dimensional Q8_0 schedule.

Two warmed servers processed the same text. Each pair alternated which build ran first. All six pairs per case had identical token IDs and no reused prefix. Time to first token (TTFT), visible text, token gaps, decode throughput and time to completion include all 16 requested output tokens where applicable. Columns show medians. Savings are the median of within-pair reductions in total time. Small differences can be noise. See the [individual trials](kernel-stripes/) for both binary hashes and the [end-to-end tests](latency.md) for the CPU and CUDA comparison.

| Model | Input | Build | TTFT ms | Visible ms | Gap p50 / p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| inkling2 | 32 | base | 460.4 | 460.4 | 57.8 / 65.2 | 17.08 | 1.335 | 1.309–1.448 | — | — |
| inkling2 | 32 | test | 451.8 | 451.8 | 55.8 / 63.2 | 17.71 | 1.298 | 1.290–1.358 | +2.91% | 5/6 |
| inkling2 | 512 | base | 3494.0 | 3494.0 | 55.4 / 63.6 | 17.62 | 4.350 | 4.270–4.435 | — | — |
| inkling2 | 512 | test | 3566.3 | 3566.3 | 56.0 / 71.9 | 17.21 | 4.404 | 4.391–4.791 | -1.96% | 1/6 |
| qwen38 | 32 | base | 638.1 | 638.1 | 201.4 / 217.9 | 4.93 | 3.674 | 3.655–4.149 | — | — |
| qwen38 | 32 | test | 641.5 | 641.5 | 201.3 / 218.3 | 4.94 | 3.685 | 3.668–3.863 | -0.10% | 2/6 |
| qwen38 | 512 | base | 7766.2 | 7766.2 | 205.2 / 221.6 | 4.84 | 10.868 | 10.403–12.226 | — | — |
| qwen38 | 512 | test | 7798.4 | 7798.4 | 204.4 / 222.6 | 4.87 | 10.944 | 10.274–11.103 | +1.60% | 5/6 |
| qwen4 | 32 | base | 269.7 | 269.7 | 44.9 / 48.8 | 22.07 | 0.965 | 0.922–1.015 | — | — |
| qwen4 | 32 | test | 251.2 | 251.2 | 45.2 / 51.0 | 21.70 | 0.937 | 0.916–1.012 | +1.41% | 3/6 |
| qwen4 | 512 | base | 2284.0 | 2284.0 | 46.1 / 52.6 | 21.27 | 3.015 | 2.913–3.106 | — | — |
| qwen4 | 512 | test | 2193.8 | 2193.8 | 46.0 / 56.5 | 21.06 | 2.914 | 2.844–3.129 | +2.91% | 3/6 |
