# Sharing Q4_K weights across two Qwen2.5 1.5B requests

[Method](README.md) · [All comparisons](captures.json) · [Native checks](native.log) · [Build](build.json)

Within each CPU path, both concurrent settings reproduced the serial answers, token IDs and the full FP32 vocabulary score digest for every output position. Counts cover two requests with 223 input and 128 output tokens in total.

Each two-input call computes one token per slot after the two first tokens. The grouped marker confirms a first use somewhere in the run. It cannot count individual matrix products. The wide control must leave this marker at zero.

| CPU path | Log | Setting | Target calls | Two-input calls | FP32 scores checked | Grouped marker |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [AVX2](raw/narrow219-check.json.gz) | [Log](raw/narrow219-check.log.gz) | solo | 128 | 0 | 19,447,808 | 0 |
| [AVX2](raw/narrow219-check.json.gz) | [Log](raw/narrow219-check.log.gz) | plain | 66 | 62 | 19,447,808 | 0 |
| [AVX2](raw/narrow219-check.json.gz) | [Log](raw/narrow219-check.log.gz) | group | 65 | 63 | 19,447,808 | 1 |
| [256-bit VNNI](raw/narrow219-vl.json.gz) | [Log](raw/narrow219-vl.log.gz) | solo | 128 | 0 | 19,447,808 | 0 |
| [256-bit VNNI](raw/narrow219-vl.json.gz) | [Log](raw/narrow219-vl.log.gz) | plain | 65 | 63 | 19,447,808 | 0 |
| [256-bit VNNI](raw/narrow219-vl.json.gz) | [Log](raw/narrow219-vl.log.gz) | group | 65 | 63 | 19,447,808 | 1 |
