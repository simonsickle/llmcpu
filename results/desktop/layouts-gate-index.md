# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Gate fuses two tanh calls with the residual mix. Rank combines the gate with both 64-wide projections. Short uses the same fused projections and omits zero low bits from eligible weights during decode. Index computes tanh with AVX2 after checking all eligible FP32 magnitudes against the local scalar function. Possible exceptions use the scalar call.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## inkling2

The cpu-op-gate+index server built its 16 KiB tanh index in 117.3 ms and tagged 15,364 exceptional magnitudes before measurement.

The cpu-op-rank+index server built its 16 KiB tanh index in 112.3 ms and tagged 15,364 exceptional magnitudes before measurement.

The cpu-op-short+index server built its 16 KiB tanh index in 113.7 ms and tagged 15,364 exceptional magnitudes before measurement.

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 8 | cpu | 428.4 | 428.4 | 50.7 | 55.3 | 19.34 | 0.793 | 0.778–0.858 | — | — |
| 32 → 8 | cpu-op-gate+index | 410.4 | 410.4 | 50.3 | 53.8 | 19.43 | 0.771 | 0.756–0.855 | +1.99% | 6/8 |
| 32 → 8 | cpu-op-rank+index | 412.1 | 412.1 | 50.7 | 54.9 | 19.21 | 0.783 | 0.763–0.853 | +1.05% | 5/8 |
| 32 → 8 | cpu-op-short+index | 412.7 | 412.7 | 49.7 | 58.7 | 19.37 | 0.782 | 0.753–0.820 | +3.18% | 5/8 |
| 32 → 64 | cpu | 427.0 | 427.0 | 51.0 | 56.5 | 19.25 | 3.702 | 3.658–3.793 | — | — |
| 32 → 64 | cpu-op-gate+index | 422.3 | 422.3 | 50.5 | 56.8 | 19.38 | 3.681 | 3.626–3.770 | +1.08% | 6/8 |
| 32 → 64 | cpu-op-rank+index | 415.4 | 415.4 | 50.2 | 57.2 | 19.44 | 3.649 | 3.614–3.712 | +1.65% | 6/8 |
| 32 → 64 | cpu-op-short+index | 417.7 | 417.7 | 49.8 | 57.5 | 19.35 | 3.676 | 3.606–3.731 | +1.19% | 5/8 |
| 256 → 8 | cpu | 1802.0 | 1802.0 | 52.8 | 61.9 | 18.43 | 2.189 | 2.145–2.416 | — | — |
| 256 → 8 | cpu-op-gate+index | 1735.7 | 1735.7 | 52.3 | 61.8 | 18.57 | 2.136 | 2.079–2.476 | +0.76% | 4/8 |
| 256 → 8 | cpu-op-rank+index | 1703.9 | 1703.9 | 52.1 | 61.1 | 18.51 | 2.096 | 2.056–2.271 | +4.69% | 7/8 |
| 256 → 8 | cpu-op-short+index | 1724.3 | 1724.3 | 51.7 | 60.7 | 18.74 | 2.106 | 2.071–2.393 | +3.31% | 6/8 |
| 256 → 64 | cpu | 1816.0 | 1816.0 | 52.8 | 60.6 | 18.48 | 5.229 | 5.178–5.347 | — | — |
| 256 → 64 | cpu-op-gate+index | 1747.2 | 1747.2 | 52.3 | 58.9 | 18.81 | 5.123 | 5.077–5.153 | +2.62% | 8/8 |
| 256 → 64 | cpu-op-rank+index | 1712.5 | 1712.5 | 52.2 | 59.5 | 18.77 | 5.067 | 5.046–5.561 | +2.92% | 7/8 |
| 256 → 64 | cpu-op-short+index | 1716.2 | 1716.2 | 51.7 | 60.3 | 18.70 | 5.094 | 5.033–5.111 | +3.17% | 8/8 |
| 1024 → 8 | cpu | 7147.6 | 7147.6 | 57.2 | 69.2 | 16.77 | 7.565 | 7.476–8.067 | — | — |
| 1024 → 8 | cpu-op-gate+index | 6965.4 | 6965.4 | 57.3 | 68.9 | 16.94 | 7.384 | 7.297–7.716 | +3.05% | 6/8 |
| 1024 → 8 | cpu-op-rank+index | 7042.8 | 7042.8 | 57.6 | 69.0 | 16.78 | 7.488 | 7.416–7.767 | +1.23% | 6/8 |
| 1024 → 8 | cpu-op-short+index | 7137.7 | 7137.7 | 56.1 | 68.3 | 17.24 | 7.557 | 7.313–7.726 | +0.92% | 5/8 |
| 1024 → 64 | cpu | 7375.7 | 7375.7 | 57.2 | 65.2 | 16.96 | 11.071 | 10.775–11.489 | — | — |
| 1024 → 64 | cpu-op-gate+index | 7072.9 | 7072.9 | 56.6 | 64.2 | 17.21 | 10.722 | 10.599–11.064 | +2.16% | 6/8 |
| 1024 → 64 | cpu-op-rank+index | 7186.5 | 7186.5 | 56.5 | 63.3 | 17.40 | 10.792 | 10.506–11.192 | +2.14% | 7/8 |
| 1024 → 64 | cpu-op-short+index | 7139.0 | 7139.0 | 55.9 | 62.8 | 17.49 | 10.717 | 10.446–11.355 | +3.10% | 7/8 |
