# Paired CPU and RTX 4090 completions on Qwen4

Both servers stay warm. Each case runs 4 times per device, with the first device alternating every round. Only one request runs at a time. Prompt reuse is disabled. The CPU can propose up to 511 tokens from the prompt or previously generated text. Qwen4 checks every proposal. The RTX 4090 runs with the same planner and window using the release CUDA backend in the bundled server. Both use the same Q4_K_M files.

The port map and survey repeat the pilot. Sensors, bins and countdown vary the format, length and arithmetic. Squares and exception test a shorter calculation and a missing row. The multiline set covers Python functions, configuration sections, a catalog and an explicit change to one entry. The checker compares text without running generated code. The checker requires all expected lines and a natural stop, allowing one outer code fence. A failed answer still contributes its timing. Only pairs with two correct answers count toward wins and ratios.

| Task | Correct CPU | Correct CUDA | Identical text | CPU wins / valid pairs | Median CUDA time ÷ CPU time | Identical token IDs |
|---|---:|---:|---:|---:|---:|---:|
| exception | 0/4 | 0/4 | 4/4 | 0/0 | — | 4/4 |
| revision | 4/4 | 4/4 | 4/4 | 0/4 | 0.155× | 4/4 |
| squares | 4/4 | 4/4 | 4/4 | 0/4 | 0.187× | 4/4 |

## Time to the answer

These are medians per device. First counts the first content or reasoning chunk. Visible counts the first nonblank answer. Gap is the longest pause between streamed chunks. Accepted and offered counts cover all requests. The paired ratio above can differ from the ratio of these medians.

| Task | Device | Tokens in → out | First ms | Visible ms | Gap ms | Decode tokens/s | End s | Accepted / offered |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| exception | CPU | 224 → 398 | 964.2 | 964.2 | 800.6 | 118.65 | 4.318 | 1540/1920 |
| exception | CUDA | 224 → 398 | 197.0 | 197.0 | 89.5 | 1065.58 | 0.567 | 1540/1920 |
| revision | CPU | 115 → 398 | 655.1 | 655.1 | 1043.7 | 143.06 | 3.444 | 1532/1532 |
| revision | CUDA | 115 → 398 | 159.0 | 159.0 | 109.7 | 1142.74 | 0.530 | 1532/1532 |
| squares | CPU | 90 → 152 | 505.7 | 505.7 | 648.5 | 164.29 | 1.428 | 592/592 |
| squares | CUDA | 90 → 152 | 115.2 | 115.2 | 59.2 | 1186.82 | 0.268 | 592/592 |
