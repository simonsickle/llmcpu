# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Core16 and core32 use diagonal Q8_0 panels on P-cores except for eight inputs at widths 1,024 through 2,304. There they pack the inputs. On E-cores they pack inputs in full groups of eight up to 16 or 32 tokens respectively. All other E-core cases keep the original panel. The presets require a hybrid processor with CPUID leaf 1A. Wide diagonal products use 96-block segments. Long packs diagonal Q8_0 panels for batches of at least 256 tokens, with 96-block segments for wide matrices. The control uses the standard ordered panel.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 4 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 8 | cpu | 268.3 | 268.3 | 45.1 | 50.1 | 21.54 | 0.592 | 0.565–0.614 | — | — |
| 32 → 8 | cpu-op-long | 260.1 | 260.1 | 45.1 | 46.5 | 22.07 | 0.583 | 0.564–0.594 | +2.08% | 3/4 |
| 32 → 8 | cpu-op-core16 | 247.7 | 247.7 | 45.0 | 48.5 | 21.94 | 0.576 | 0.564–0.599 | +1.88% | 2/4 |
| 32 → 8 | cpu-op-core32 | 253.6 | 253.6 | 46.1 | 53.4 | 20.76 | 0.595 | 0.563–0.610 | +0.52% | 3/4 |
| 128 → 8 | cpu | 753.3 | 753.3 | 45.3 | 47.1 | 21.85 | 1.073 | 1.043–1.105 | — | — |
| 128 → 8 | cpu-op-long | 706.9 | 706.9 | 45.6 | 47.1 | 21.91 | 1.030 | 1.012–1.047 | +4.09% | 4/4 |
| 128 → 8 | cpu-op-core16 | 722.4 | 722.4 | 45.0 | 50.0 | 21.72 | 1.045 | 1.006–1.081 | +0.60% | 4/4 |
| 128 → 8 | cpu-op-core32 | 735.3 | 735.3 | 45.7 | 52.9 | 21.42 | 1.062 | 1.040–1.096 | +0.14% | 2/4 |
| 512 → 8 | cpu | 2208.7 | 2208.7 | 46.0 | 56.2 | 20.74 | 2.552 | 2.531–2.600 | — | — |
| 512 → 8 | cpu-op-long | 2129.1 | 2129.1 | 45.9 | 52.5 | 21.35 | 2.466 | 2.449–2.496 | +3.75% | 4/4 |
| 512 → 8 | cpu-op-core16 | 2146.1 | 2146.1 | 46.5 | 52.1 | 21.15 | 2.484 | 2.473–2.549 | +2.74% | 3/4 |
| 512 → 8 | cpu-op-core32 | 2134.4 | 2134.4 | 47.3 | 52.3 | 20.85 | 2.476 | 2.456–2.501 | +3.19% | 4/4 |
| 2048 → 8 | cpu | 9933.5 | 9933.5 | 49.3 | 58.1 | 19.70 | 10.292 | 10.197–10.584 | — | — |
| 2048 → 8 | cpu-op-long | 9551.9 | 9551.9 | 49.3 | 57.2 | 19.40 | 9.912 | 9.866–10.609 | +3.39% | 3/4 |
| 2048 → 8 | cpu-op-core16 | 9587.7 | 9587.7 | 49.4 | 57.9 | 19.64 | 9.944 | 9.738–10.614 | +2.78% | 3/4 |
| 2048 → 8 | cpu-op-core32 | 9637.0 | 9637.0 | 49.5 | 57.6 | 19.71 | 9.992 | 9.926–10.245 | +3.17% | 4/4 |
