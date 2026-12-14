# Screening pairs of speculative tokens

This first timing pass uses at most seven proposals. All 64 comparisons with the original splice engine returned identical CPU token IDs. A low-priority test process ran during part of the sweep. The engines ran in sequence, so a change in first-token time can reflect normal prompt variation. On the short-copy task both screens increased median end time on both models. For ordinary 32 → 64 generation, Qwen4 dropped from 3.232 to 3.048 seconds with the fitted screen, and Inkling from 3.874 to 3.767 seconds with the extra residual bit.

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

The screened splice variants share the vocabulary unpack across pairs of proposed positions and compute separate score bounds. Only the target can accept a proposal. See the [paired verification procedure](../../scripts/check_screen.py).

Sign uses fitted three-bit estimates. Sign-mixed starts with the mixed estimates. Both read one additional bit per coordinate only for rows that survive the first bound. A second bound selects rows for the original dot product. These runs require greedy decoding. See [residual bound checks](screen-sign.md).

## qwen4

GGUF `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu-splice | 0.322 | 1.147 | 1.147 | 1.205 | Paris |
| cpu-splice-fit | 0.266 | 1.203 | 1.203 | 1.264 | Paris |
| cpu-splice-sign | 0.256 | 1.282 | 1.282 | 1.340 | Paris |

| Tokens in → out | cpu-splice end s | cpu-splice-fit end s | cpu-splice-sign end s | cpu-splice / cpu-splice-fit | Same IDs |
|---|---:|---:|---:|---:|---:|
| 32 → 64 | 3.232 | 3.048 | 3.050 | 1.06× | 4/4 |
| 88 copy → 48 | 1.198 | 1.221 | 1.207 | 0.98× | 4/4 |
| 323 edit → 112 | 3.486 | 3.202 | 3.146 | 1.09× | 4/4 |
| 209 series → 160 | 3.378 | 3.426 | 3.417 | 0.99× | 4/4 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu-splice and cpu-splice-fit trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu-splice |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu-splice | 32 → 64 | 274.2 | 274.2 | 46.0 | 55.3 | 21.11 | 3.232 | 3.190–3.762 | — |
| cpu-splice-fit | 32 → 64 | 273.0 | 273.0 | 43.4 | 51.4 | 22.59 | 3.048 | 3.029–3.527 | 4/4 |
| cpu-splice-sign | 32 → 64 | 254.0 | 254.0 | 42.8 | 54.1 | 22.54 | 3.050 | 2.954–3.588 | 4/4 |
| cpu-splice | 88 copy → 48 | 533.5 | 533.5 | 0.0 | 102.8 | 70.56 | 1.198 | 1.182–1.331 | — |
| cpu-splice-fit | 88 copy → 48 | 525.1 | 525.1 | 0.0 | 109.7 | 67.39 | 1.221 | 1.173–1.410 | 4/4 |
| cpu-splice-sign | 88 copy → 48 | 542.5 | 542.5 | 0.0 | 103.7 | 70.75 | 1.207 | 1.161–1.337 | 4/4 |
| cpu-splice | 323 edit → 112 | 1782.1 | 1834.9 | 0.0 | 107.0 | 65.07 | 3.486 | 3.291–3.623 | — |
| cpu-splice-fit | 323 edit → 112 | 1479.2 | 1528.7 | 0.0 | 109.0 | 64.87 | 3.202 | 3.134–3.468 | 4/4 |
| cpu-splice-sign | 323 edit → 112 | 1479.9 | 1528.1 | 0.0 | 107.9 | 66.60 | 3.146 | 3.125–3.671 | 4/4 |
| cpu-splice | 209 series → 160 | 1007.4 | 1119.2 | 0.0 | 109.6 | 67.08 | 3.378 | 3.337–3.419 | — |
| cpu-splice-fit | 209 series → 160 | 1002.5 | 1119.7 | 0.0 | 111.5 | 66.05 | 3.426 | 3.385–3.581 | 4/4 |
| cpu-splice-sign | 209 series → 160 | 1034.1 | 1145.2 | 0.0 | 110.8 | 66.79 | 3.417 | 3.365–3.587 | 4/4 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu-splice | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-splice | 32 → 64 | 8 | 32 | 25.0% | 4/4 | +0.0% |
| cpu-splice | 88 copy → 48 | 160 | 160 | 100.0% | 4/4 | +0.0% |
| cpu-splice | 323 edit → 112 | 372 | 372 | 100.0% | 4/4 | +0.0% |
| cpu-splice | 209 series → 160 | 548 | 580 | 94.5% | 4/4 | +0.0% |
| cpu-splice-fit | 32 → 64 | 8 | 32 | 25.0% | 4/4 | +5.7% |
| cpu-splice-fit | 88 copy → 48 | 160 | 160 | 100.0% | 4/4 | -2.0% |
| cpu-splice-fit | 323 edit → 112 | 372 | 372 | 100.0% | 4/4 | +8.2% |
| cpu-splice-fit | 209 series → 160 | 548 | 580 | 94.5% | 4/4 | -1.4% |
| cpu-splice-sign | 32 → 64 | 8 | 32 | 25.0% | 4/4 | +5.6% |
| cpu-splice-sign | 88 copy → 48 | 160 | 160 | 100.0% | 4/4 | -0.8% |
| cpu-splice-sign | 323 edit → 112 | 372 | 372 | 100.0% | 4/4 | +9.8% |
| cpu-splice-sign | 209 series → 160 | 548 | 580 | 94.5% | 4/4 | -1.1% |

## inkling2

GGUF `Inkling-2-Mini-Q4_K_M.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu-splice | 0.336 | 2.213 | 4.826 | 4.941 | Paris |
| cpu-splice-fit | 0.378 | 2.122 | 4.624 | 4.751 | Paris |
| cpu-splice-sign | 0.407 | 1.982 | 4.609 | 4.745 | Paris |

| Tokens in → out | cpu-splice end s | cpu-splice-fit end s | cpu-splice-sign end s | cpu-splice / cpu-splice-fit | Same IDs |
|---|---:|---:|---:|---:|---:|
| 32 → 64 | 3.874 | 3.776 | 3.767 | 1.03× | 4/4 |
| 92 copy → 48 | 1.969 | 2.026 | 2.067 | 0.97× | 4/4 |
| 379 edit → 112 | 5.387 | 5.362 | 5.227 | 1.00× | 4/4 |
| 251 series → 160 | 5.659 | 5.582 | 5.516 | 1.01× | 4/4 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu-splice and cpu-splice-fit trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu-splice |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu-splice | 32 → 64 | 446.9 | 446.9 | 52.7 | 68.5 | 18.38 | 3.874 | 3.788–4.178 | — |
| cpu-splice-fit | 32 → 64 | 431.9 | 431.9 | 50.8 | 71.7 | 18.84 | 3.776 | 3.692–4.095 | 4/4 |
| cpu-splice-sign | 32 → 64 | 450.4 | 450.4 | 51.0 | 66.9 | 18.94 | 3.767 | 3.730–3.965 | 4/4 |
| cpu-splice | 92 copy → 48 | 933.4 | 933.4 | 0.0 | 165.1 | 45.75 | 1.969 | 1.923–2.028 | — |
| cpu-splice-fit | 92 copy → 48 | 919.9 | 919.9 | 0.0 | 169.9 | 43.48 | 2.026 | 1.954–2.099 | 4/4 |
| cpu-splice-sign | 92 copy → 48 | 951.4 | 951.4 | 0.0 | 180.2 | 42.04 | 2.067 | 2.036–2.115 | 4/4 |
| cpu-splice | 379 edit → 112 | 2742.5 | 2922.6 | 0.0 | 185.4 | 42.74 | 5.387 | 5.196–5.485 | — |
| cpu-splice-fit | 379 edit → 112 | 2725.8 | 2918.4 | 0.0 | 188.0 | 42.26 | 5.362 | 5.180–5.440 | 4/4 |
| cpu-splice-sign | 379 edit → 112 | 2589.9 | 2804.9 | 0.0 | 187.9 | 41.84 | 5.227 | 5.172–5.727 | 4/4 |
| cpu-splice | 251 series → 160 | 1995.3 | 2184.0 | 0.0 | 184.1 | 43.41 | 5.659 | 5.429–5.887 | — |
| cpu-splice-fit | 251 series → 160 | 1771.3 | 1960.8 | 0.0 | 190.8 | 42.15 | 5.582 | 5.501–5.903 | 4/4 |
| cpu-splice-sign | 251 series → 160 | 1753.9 | 1941.8 | 0.0 | 188.8 | 42.51 | 5.516 | 5.446–5.928 | 4/4 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu-splice | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-splice | 32 → 64 | 16 | 52 | 30.8% | 4/4 | +0.0% |
| cpu-splice | 92 copy → 48 | 160 | 160 | 100.0% | 4/4 | +0.0% |
| cpu-splice | 379 edit → 112 | 388 | 388 | 100.0% | 4/4 | +0.0% |
| cpu-splice | 251 series → 160 | 556 | 556 | 100.0% | 4/4 | +0.0% |
| cpu-splice-fit | 32 → 64 | 16 | 52 | 30.8% | 4/4 | +2.5% |
| cpu-splice-fit | 92 copy → 48 | 160 | 160 | 100.0% | 4/4 | -2.9% |
| cpu-splice-fit | 379 edit → 112 | 388 | 388 | 100.0% | 4/4 | +0.5% |
| cpu-splice-fit | 251 series → 160 | 556 | 556 | 100.0% | 4/4 | +1.4% |
| cpu-splice-sign | 32 → 64 | 16 | 52 | 30.8% | 4/4 | +2.8% |
| cpu-splice-sign | 92 copy → 48 | 160 | 160 | 100.0% | 4/4 | -5.0% |
| cpu-splice-sign | 379 edit → 112 | 388 | 388 | 100.0% | 4/4 | +3.0% |
| cpu-splice-sign | 251 series → 160 | 556 | 556 | 100.0% | 4/4 | +2.5% |
