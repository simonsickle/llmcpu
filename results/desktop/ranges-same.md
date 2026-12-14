# Paired CPU and RTX 4090 completions on Qwen4

Both servers stay warm. Each case runs 4 times per device, with the first device alternating every round. Only one request runs at a time. Prompt reuse is disabled. The CPU can propose up to 511 tokens from the prompt or previously generated text. Qwen4 checks every proposal. The RTX 4090 runs with the same planner and window using the release CUDA backend in the bundled server. Both use the same Q4_K_M files.

The port map and survey repeat the pilot. Sensors, bins and countdown vary the format, length and arithmetic. Squares and exception test a shorter calculation and a missing row. The checker requires all expected lines and a natural stop, allowing one outer code fence. A failed answer still contributes its timing. Only pairs with two correct answers count toward wins and ratios.

| Task | Correct CPU | Correct CUDA | Identical text | CPU wins / valid pairs | Median CUDA time ÷ CPU time | Identical token IDs |
|---|---:|---:|---:|---:|---:|---:|
| port-map | 4/4 | 4/4 | 4/4 | 0/4 | 0.092× | 4/4 |
| return-visit | 4/4 | 4/4 | 4/4 | 0/4 | 0.080× | 4/4 |
| sensors | 4/4 | 4/4 | 4/4 | 0/4 | 0.093× | 4/4 |
| bins | 4/4 | 4/4 | 4/4 | 0/4 | 0.080× | 4/4 |
| countdown | 4/4 | 4/4 | 4/4 | 0/4 | 0.108× | 4/4 |
| squares | 4/4 | 4/4 | 4/4 | 0/4 | 0.189× | 4/4 |
| exception | 0/4 | 0/4 | 4/4 | 0/0 | — | 4/4 |

## Time to the answer

These are medians per device. First counts the first content or reasoning chunk. Visible counts the first nonblank answer. Gap is the longest pause between streamed chunks. Accepted and offered counts cover all requests. The paired ratio above can differ from the ratio of these medians.

| Task | Device | Tokens in → out | First ms | Visible ms | Gap ms | Decode tokens/s | End s | Accepted / offered |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| port-map | CPU | 152 → 880 | 796.0 | 796.0 | 2253.3 | 209.94 | 4.998 | 3500/3500 |
| port-map | CUDA | 152 → 880 | 172.1 | 172.1 | 126.5 | 3260.59 | 0.476 | 3500/3500 |
| return-visit | CPU | 745 → 689 | 2894.2 | 2894.2 | 2423.4 | 195.38 | 6.460 | 2736/2736 |
| return-visit | CUDA | 745 → 689 | 268.4 | 268.4 | 120.1 | 2949.55 | 0.514 | 2736/2736 |
| sensors | CPU | 167 → 936 | 845.3 | 845.3 | 2330.0 | 210.73 | 5.308 | 3724/3724 |
| sensors | CUDA | 167 → 936 | 203.1 | 203.1 | 125.6 | 3449.26 | 0.493 | 3724/3724 |
| bins | CPU | 129 → 1056 | 715.8 | 715.8 | 2432.1 | 211.20 | 5.734 | 4204/4204 |
| bins | CUDA | 129 → 1056 | 154.0 | 154.0 | 119.7 | 3694.64 | 0.461 | 4204/4204 |
| countdown | CPU | 143 → 792 | 775.9 | 775.9 | 2300.9 | 207.85 | 4.597 | 3148/3148 |
| countdown | CUDA | 143 → 792 | 238.1 | 238.1 | 123.8 | 3115.29 | 0.503 | 3148/3148 |
| squares | CPU | 90 → 152 | 512.3 | 512.3 | 644.3 | 164.84 | 1.426 | 592/592 |
| squares | CUDA | 90 → 152 | 162.6 | 162.6 | 58.0 | 1466.31 | 0.269 | 592/592 |
| exception | CPU | 224 → 398 | 927.3 | 927.3 | 2418.9 | 63.61 | 7.167 | 1528/4052 |
| exception | CUDA | 224 → 398 | 197.2 | 197.2 | 142.4 | 575.37 | 0.889 | 1528/4052 |
