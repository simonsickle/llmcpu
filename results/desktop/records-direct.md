# Paired CPU and RTX 4090 completions on Qwen4

Both servers stay warm. Each case runs 4 times per device, with the first device alternating every round. Only one request runs at a time. Prompt reuse is disabled. The CPU can propose up to 511 tokens from the prompt or previously generated text. Qwen4 checks every proposal. The RTX 4090 runs with ordinary greedy decoding. Both use the same Q4_K_M files.

The multiline set covers Python functions, configuration sections, a catalog and an explicit change to one entry. The checker compares text without running generated code. The checker requires all expected lines and a natural stop, allowing one outer code fence. A failed answer still contributes its timing. Only pairs with two correct answers count toward wins and ratios.

| Task | Correct CPU | Correct CUDA | Identical text | CPU wins / valid pairs | Median CUDA time ÷ CPU time |
|---|---:|---:|---:|---:|---:|
| functions | 4/4 | 4/4 | 4/4 | 3/4 | 1.162× |
| sections | 4/4 | 4/4 | 4/4 | 4/4 | 1.252× |
| catalog | 4/4 | 4/4 | 4/4 | 4/4 | 1.224× |
| revision | 4/4 | 4/4 | 4/4 | 0/4 | 0.842× |

## Time to the answer

These are medians per device. First counts the first content or reasoning chunk. Visible counts the first nonblank answer. Gap is the longest pause between streamed chunks. Accepted and offered counts cover all requests. The paired ratio above can differ from the ratio of these medians.

| Task | Device | Tokens in → out | First ms | Visible ms | Gap ms | Decode tokens/s | End s | Accepted / offered |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| functions | CPU | 146 → 784 | 765.6 | 765.6 | 2334.3 | 202.13 | 4.642 | 3116/3116 |
| functions | CUDA | 146 → 784 | 154.5 | 154.5 | 21.9 | 146.20 | 5.504 | — |
| sections | CPU | 179 → 960 | 893.4 | 893.4 | 2304.0 | 212.22 | 5.411 | 3820/3820 |
| sections | CUDA | 179 → 960 | 154.4 | 154.4 | 22.5 | 145.81 | 6.755 | — |
| catalog | CPU | 178 → 979 | 890.0 | 890.0 | 2360.5 | 208.70 | 5.580 | 3896/3896 |
| catalog | CUDA | 178 → 979 | 150.1 | 150.1 | 22.7 | 146.42 | 6.790 | — |
| revision | CPU | 115 → 398 | 620.5 | 620.5 | 1025.7 | 146.37 | 3.352 | 1532/1532 |
| revision | CUDA | 115 → 398 | 127.4 | 127.4 | 16.7 | 148.22 | 2.821 | — |
