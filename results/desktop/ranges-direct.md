# Paired CPU and RTX 4090 completions on Qwen4

Both servers stay warm. Each case runs 4 times per device, with the first device alternating every round. Only one request runs at a time. Prompt reuse is disabled. The CPU can propose up to 511 tokens from the prompt or previously generated text. Qwen4 checks every proposal. The RTX 4090 runs with ordinary greedy decoding. Both use the same Q4_K_M files.

The port map and survey repeat the pilot. Sensors, bins and countdown vary the format, length and arithmetic. Squares and exception test a shorter calculation and a missing row. The checker requires all expected lines and a natural stop, allowing one outer code fence. A failed answer still contributes its timing. Only pairs with two correct answers count toward wins and ratios.

| Task | Correct CPU | Correct CUDA | Identical text | CPU wins / valid pairs | Median CUDA time ÷ CPU time |
|---|---:|---:|---:|---:|---:|
| port-map | 4/4 | 4/4 | 4/4 | 4/4 | 1.167× |
| return-visit | 4/4 | 4/4 | 4/4 | 0/4 | 0.762× |
| sensors | 4/4 | 4/4 | 4/4 | 4/4 | 1.184× |
| bins | 4/4 | 4/4 | 4/4 | 4/4 | 1.305× |
| countdown | 4/4 | 4/4 | 4/4 | 4/4 | 1.197× |
| squares | 4/4 | 4/4 | 4/4 | 0/4 | 0.798× |
| exception | 0/4 | 0/4 | 4/4 | 0/0 | — |

## Time to the answer

These are medians per device. First counts the first content or reasoning chunk. Visible counts the first nonblank answer. Gap is the longest pause between streamed chunks. Accepted and offered counts cover all requests. The paired ratio above can differ from the ratio of these medians.

| Task | Device | Tokens in → out | First ms | Visible ms | Gap ms | Decode tokens/s | End s | Accepted / offered |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| port-map | CPU | 152 → 880 | 839.0 | 839.0 | 2421.6 | 197.31 | 5.272 | 3500/3500 |
| port-map | CUDA | 152 → 880 | 232.7 | 232.7 | 14.1 | 148.44 | 6.154 | — |
| return-visit | CPU | 745 → 689 | 2908.2 | 2908.2 | 2429.4 | 194.50 | 6.483 | 2736/2736 |
| return-visit | CUDA | 745 → 689 | 262.4 | 262.4 | 14.8 | 146.95 | 4.968 | — |
| sensors | CPU | 167 → 936 | 850.5 | 850.5 | 2358.8 | 204.23 | 5.425 | 3724/3724 |
| sensors | CUDA | 167 → 936 | 208.6 | 208.6 | 22.8 | 146.76 | 6.566 | — |
| bins | CPU | 129 → 1056 | 691.6 | 691.6 | 2323.9 | 215.24 | 5.612 | 4204/4204 |
| bins | CUDA | 129 → 1056 | 150.9 | 150.9 | 22.1 | 146.49 | 7.353 | — |
| countdown | CPU | 143 → 792 | 733.3 | 733.3 | 2324.5 | 204.49 | 4.620 | 3148/3148 |
| countdown | CUDA | 143 → 792 | 148.9 | 148.9 | 22.4 | 147.27 | 5.529 | — |
| squares | CPU | 90 → 152 | 524.0 | 524.0 | 639.1 | 165.97 | 1.441 | 592/592 |
| squares | CUDA | 90 → 152 | 148.9 | 148.9 | 16.3 | 148.34 | 1.174 | — |
| exception | CPU | 224 → 398 | 915.4 | 915.4 | 2456.0 | 63.61 | 7.162 | 1528/4052 |
| exception | CUDA | 224 → 398 | 141.0 | 141.0 | 18.2 | 147.41 | 2.851 | — |
