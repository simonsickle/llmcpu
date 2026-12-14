# Arithmetic changes in the prompt kernels

Two intermediate Windows builds used the same pinned upstream source, prepared GGUF files, thread placement and workload. This paired experiment isolates three assembly changes introduced together. It compares floating-point conversion by a biased integer sum, reuse of Q4_K scale products and a shorter Q4_K header unpack. See the [derivations](reversible.md). The earlier binary already includes AVX-VNNI assembly and Q6_K folding. Both builds leave [two-dimensional scheduling](layouts-tile4.md) disabled.

Each server ran a warm-up. Six rounds alternated which server went first. The client sent text, disabled prefix reuse and collected exactly 16 generated tokens. Times include the trip to the local server and back. Columns show medians, with savings computed within each pair before taking the median. The [trial files](kernel-changes/) identify the two local binary snapshots by SHA-256. They are intermediate development builds, and the ordinary build instructions produce the newer source. Use the [matched CPU and CUDA tests](latency.md) for the current comparison.

| Model | Input | Build | TTFT ms | Visible ms | Gap p50 / p95 ms | Tokens/s | End s | Range s | Paired savings | Wins |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| inkling2 | 32 | base | 437.7 | 437.7 | 51.0 / 60.3 | 19.09 | 1.223 | 1.202–1.272 | — | — |
| inkling2 | 32 | test | 428.5 | 428.5 | 50.8 / 59.4 | 18.98 | 1.220 | 1.193–1.308 | -0.20% | 3/6 |
| inkling2 | 512 | base | 3510.4 | 3510.4 | 54.4 / 61.7 | 18.13 | 4.343 | 4.306–4.610 | — | — |
| inkling2 | 512 | test | 3440.9 | 3440.9 | 54.4 / 63.4 | 17.71 | 4.317 | 4.205–4.521 | +1.23% | 4/6 |
| qwen38 | 32 | base | 671.7 | 671.7 | 201.7 / 218.0 | 4.94 | 3.734 | 3.662–3.806 | — | — |
| qwen38 | 32 | test | 644.6 | 644.6 | 202.0 / 218.1 | 4.91 | 3.701 | 3.666–3.786 | +0.64% | 4/6 |
| qwen38 | 512 | base | 8661.5 | 8661.5 | 206.0 / 225.4 | 4.82 | 11.775 | 11.331–12.508 | — | — |
| qwen38 | 512 | test | 8106.8 | 8106.8 | 205.0 / 220.4 | 4.85 | 11.207 | 11.059–11.745 | +5.32% | 5/6 |
| qwen4 | 32 | base | 264.5 | 264.5 | 45.8 / 52.9 | 21.33 | 0.968 | 0.941–1.102 | — | — |
| qwen4 | 32 | test | 248.5 | 248.5 | 45.1 / 50.7 | 21.60 | 0.953 | 0.925–1.022 | +3.23% | 5/6 |
| qwen4 | 512 | base | 2393.8 | 2393.8 | 46.0 / 51.5 | 21.39 | 3.092 | 3.019–3.413 | — | — |
| qwen4 | 512 | test | 2232.7 | 2232.7 | 46.2 / 54.5 | 20.97 | 2.943 | 2.920–3.085 | +4.96% | 6/6 |

All 72 trials produced identical token IDs within each model and input length. The first-token gain was larger on 512-token prompts for Qwen4 and Qwen3.8. Small differences like the two short Inkling measurements were within their run-to-run variation.

The two binary digests are recorded below.

- base `aa86168e5fa9d1e433ea2e99bbe6115b237084b14d941c02938c052d0c8ded93`
- test `8454690c833ef0d84f89e2abf600bd86222986cdab90971b50da487d1f96e1f0`
