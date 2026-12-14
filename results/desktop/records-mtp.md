# Paired CPU and RTX 4090 completions on Qwen4

Both servers stay warm. Each case runs 2 times per device, with the first device alternating every round. Only one request runs at a time. Prompt reuse is disabled. The CPU can propose up to 511 tokens from the prompt or previously generated text. Qwen4 checks every proposal. The RTX 4090 runs with a three-token MTP draft. Both use the same Q4_K_M files.

The multiline set covers Python functions, configuration sections, a catalog and an explicit change to one entry. The checker compares text without running generated code. The checker requires all expected lines and a natural stop, allowing one outer code fence. A failed answer still contributes its timing. Only pairs with two correct answers count toward wins and ratios.

| Task | Correct CPU | Correct CUDA | Identical text | CPU wins / valid pairs | Median CUDA time ÷ CPU time |
|---|---:|---:|---:|---:|---:|
| functions | 2/2 | 2/2 | 2/2 | 0/2 | 0.545× |
| sections | 2/2 | 2/2 | 2/2 | 0/2 | 0.575× |
| catalog | 2/2 | 2/2 | 2/2 | 0/2 | 0.588× |
| revision | 2/2 | 2/2 | 2/2 | 0/2 | 0.417× |

## Time to the answer

These are medians per device. First counts the first content or reasoning chunk. Visible counts the first nonblank answer. Gap is the longest pause between streamed chunks. Accepted and offered counts cover all requests. The paired ratio above can differ from the ratio of these medians.

| Task | Device | Tokens in → out | First ms | Visible ms | Gap ms | Decode tokens/s | End s | Accepted / offered |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| functions | CPU | 146 → 784 | 940.9 | 940.9 | 2415.2 | 195.43 | 4.966 | 1558/1558 |
| functions | CUDA | 146 → 784 | 190.1 | 190.1 | 30.6 | 311.60 | 2.703 | 1175/1176 |
| sections | CPU | 179 → 960 | 922.6 | 922.6 | 2451.9 | 199.41 | 5.750 | 1910/1910 |
| sections | CUDA | 179 → 960 | 218.1 | 218.1 | 26.2 | 310.73 | 3.305 | 1438/1440 |
| catalog | CPU | 178 → 979 | 942.1 | 942.1 | 2338.9 | 209.74 | 5.624 | 1948/1948 |
| catalog | CUDA | 178 → 979 | 185.7 | 185.7 | 30.5 | 313.26 | 3.308 | 1466/1470 |
| revision | CPU | 115 → 398 | 629.1 | 629.1 | 1098.8 | 135.62 | 3.572 | 766/766 |
| revision | CUDA | 115 → 398 | 170.5 | 170.5 | 30.0 | 302.75 | 1.482 | 594/600 |
