# Paired CPU and RTX 4090 completions on Qwen4

Both servers stay warm. Each case runs 2 times per device, with the first device alternating every round. Only one request runs at a time. Prompt reuse is disabled. The CPU can propose up to 511 tokens from the prompt or previously generated text. Qwen4 checks every proposal. The RTX 4090 runs with a three-token MTP draft. Both use the same Q4_K_M files.

The port map and survey repeat the pilot. Sensors, bins and countdown vary the format, length and arithmetic. Squares and exception test a shorter calculation and a missing row. The checker requires all expected lines and a natural stop, allowing one outer code fence. A failed answer still contributes its timing. Only pairs with two correct answers count toward wins and ratios.

| Task | Correct CPU | Correct CUDA | Identical text | CPU wins / valid pairs | Median CUDA time ÷ CPU time |
|---|---:|---:|---:|---:|---:|
| port-map | 2/2 | 2/2 | 2/2 | 0/2 | 0.578× |
| return-visit | 2/2 | 2/2 | 2/2 | 0/2 | 0.363× |
| sensors | 2/2 | 2/2 | 2/2 | 0/2 | 0.606× |
| bins | 2/2 | 2/2 | 2/2 | 0/2 | 0.643× |
| countdown | 2/2 | 2/2 | 2/2 | 0/2 | 0.592× |
| squares | 2/2 | 2/2 | 2/2 | 0/2 | 0.473× |
| exception | 0/2 | 0/2 | 2/2 | 0/0 | — |

## Time to the answer

These are medians per device. First counts the first content or reasoning chunk. Visible counts the first nonblank answer. Gap is the longest pause between streamed chunks. Accepted and offered counts cover all requests. The paired ratio above can differ from the ratio of these medians.

| Task | Device | Tokens in → out | First ms | Visible ms | Gap ms | Decode tokens/s | End s | Accepted / offered |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| port-map | CPU | 152 → 880 | 958.3 | 958.3 | 2543.1 | 198.18 | 5.409 | 1750/1750 |
| port-map | CUDA | 152 → 880 | 211.0 | 211.0 | 31.1 | 301.84 | 3.124 | 1320/1320 |
| return-visit | CPU | 745 → 689 | 3305.2 | 3305.2 | 2440.9 | 193.93 | 6.868 | 1368/1368 |
| return-visit | CUDA | 745 → 689 | 246.6 | 246.6 | 24.3 | 309.07 | 2.473 | 1032/1032 |
| sensors | CPU | 167 → 936 | 844.8 | 844.8 | 2291.5 | 207.85 | 5.365 | 1862/1862 |
| sensors | CUDA | 167 → 936 | 225.0 | 225.0 | 28.1 | 308.80 | 3.253 | 1404/1404 |
| bins | CPU | 129 → 1056 | 697.2 | 697.2 | 2308.7 | 216.51 | 5.591 | 2102/2102 |
| bins | CUDA | 129 → 1056 | 174.9 | 174.9 | 28.6 | 308.26 | 3.598 | 1580/1590 |
| countdown | CPU | 143 → 792 | 760.5 | 760.5 | 2289.6 | 206.93 | 4.596 | 1574/1574 |
| countdown | CUDA | 143 → 792 | 169.7 | 169.7 | 24.1 | 310.09 | 2.722 | 1188/1188 |
| squares | CPU | 90 → 152 | 530.3 | 530.3 | 631.3 | 167.70 | 1.435 | 296/296 |
| squares | CUDA | 90 → 152 | 180.0 | 180.0 | 21.8 | 302.08 | 0.680 | 226/234 |
| exception | CPU | 224 → 398 | 942.4 | 942.4 | 2395.7 | 63.80 | 7.171 | 764/2026 |
| exception | CUDA | 224 → 398 | 155.5 | 155.5 | 22.7 | 306.78 | 1.450 | 594/600 |
