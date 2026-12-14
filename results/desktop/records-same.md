# Paired CPU and RTX 4090 completions on Qwen4

Both servers stay warm. Each case runs 2 times per device, with the first device alternating every round. Only one request runs at a time. Prompt reuse is disabled. The CPU can propose up to 511 tokens from the prompt or previously generated text. Qwen4 checks every proposal. The RTX 4090 runs with the same planner and window using the release CUDA backend in the bundled server. Both use the same Q4_K_M files.

The multiline set covers Python functions, configuration sections, a catalog and an explicit change to one entry. The checker compares text without running generated code. The checker requires all expected lines and a natural stop, allowing one outer code fence. A failed answer still contributes its timing. Only pairs with two correct answers count toward wins and ratios.

| Task | Correct CPU | Correct CUDA | Identical text | CPU wins / valid pairs | Median CUDA time ÷ CPU time | Identical token IDs |
|---|---:|---:|---:|---:|---:|---:|
| functions | 2/2 | 2/2 | 2/2 | 0/2 | 0.101× | 2/2 |
| sections | 2/2 | 2/2 | 2/2 | 0/2 | 0.088× | 2/2 |
| catalog | 2/2 | 2/2 | 2/2 | 0/2 | 0.086× | 2/2 |
| revision | 2/2 | 2/2 | 2/2 | 0/2 | 0.105× | 2/2 |

## Time to the answer

These are medians per device. First counts the first content or reasoning chunk. Visible counts the first nonblank answer. Gap is the longest pause between streamed chunks. Accepted and offered counts cover all requests. The paired ratio above can differ from the ratio of these medians.

| Task | Device | Tokens in → out | First ms | Visible ms | Gap ms | Decode tokens/s | End s | Accepted / offered |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| functions | CPU | 146 → 784 | 987.1 | 987.1 | 2504.6 | 188.43 | 5.166 | 1558/1558 |
| functions | CUDA | 146 → 784 | 234.7 | 234.7 | 165.9 | 2770.35 | 0.539 | 1558/1558 |
| sections | CPU | 179 → 960 | 936.4 | 936.4 | 2367.1 | 206.98 | 5.586 | 1910/1910 |
| sections | CUDA | 179 → 960 | 189.9 | 189.9 | 127.5 | 3422.03 | 0.488 | 1910/1910 |
| catalog | CPU | 178 → 979 | 918.7 | 918.7 | 2297.5 | 213.43 | 5.521 | 1948/1948 |
| catalog | CUDA | 178 → 979 | 177.0 | 177.0 | 121.6 | 3528.62 | 0.474 | 1948/1948 |
| revision | CPU | 115 → 398 | 646.8 | 646.8 | 2520.8 | 76.02 | 5.879 | 766/1774 |
| revision | CUDA | 115 → 398 | 160.5 | 160.5 | 144.5 | 882.89 | 0.619 | 766/1774 |
