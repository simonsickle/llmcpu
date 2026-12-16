# Two simultaneous Qwen2.5 1.5B requests on three CPU workers

[Method](README.md) · [All comparisons](captures.json) · [Native checks](native.log) · [Build](build.json) · [Single-worker screen](../summary.md)

For each recorded CPU path, all three two-slot settings matched the serial reference on prompt and output IDs, text and every delivered token’s FP32 vocabulary score digest. Each setting processes 223 input tokens and returns 128 tokens across the two answers.

A two-input call computes one new token for each slot. Up to 63 such calls are possible after the first tokens. The marker confirms the first use of the selected loop. It does not count how many matrix products used it.

| CPU path | Log | Setting | Target calls | Two-input calls | FP32 scores checked | Variant marker |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [AVX-512 VNNI](raw/dual213-check.json.gz) | [Log](raw/dual213-check.log.gz) | solo | 128 | 0 | 19,447,808 | 0 |
| [AVX-512 VNNI](raw/dual213-check.json.gz) | [Log](raw/dual213-check.log.gz) | plain | 65 | 63 | 19,447,808 | 0 |
| [AVX-512 VNNI](raw/dual213-check.json.gz) | [Log](raw/dual213-check.log.gz) | split | 66 | 62 | 19,447,808 | 1 |
| [AVX-512 VNNI](raw/dual213-check.json.gz) | [Log](raw/dual213-check.log.gz) | t0_2 | 65 | 63 | 19,447,808 | 1 |
| [AVX2](raw/dual213-avx2.json.gz) | [Log](raw/dual213-avx2.log.gz) | solo | 128 | 0 | 19,447,808 | 0 |
| [AVX2](raw/dual213-avx2.json.gz) | [Log](raw/dual213-avx2.log.gz) | plain | 65 | 63 | 19,447,808 | 0 |
| [AVX2](raw/dual213-avx2.json.gz) | [Log](raw/dual213-avx2.log.gz) | split | 66 | 62 | 19,447,808 | 0 |
| [AVX2](raw/dual213-avx2.json.gz) | [Log](raw/dual213-avx2.log.gz) | t0_2 | 66 | 62 | 19,447,808 | 0 |
