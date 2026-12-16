# Four simultaneous Qwen2.5 1.5B requests

[Method and criteria](README.md) · [Comparisons](captures.json) · [Native checks](native.log) · [Build](build.json)

## Score checks

Within each CPU path, both concurrent settings matched the serial prompt IDs, output IDs, text, stop reasons and all FP32 vocabulary score digests. Each setting processed 307 prompt tokens and generated 256 tokens across four requests.

Calls include four prompts. The four width columns count decode calls after those prompts. The minimum for width four comes from total calls alone. A marker shows first use of the selected kernel somewhere in a run. It cannot count matrix products.

| CPU path | Log | Setting | Calls | Width 1 | Width 2 | Width 3 | Width 4 | Min 4 | FP32 scores | Marker |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [AVX-512 VNNI](raw/quad233-check.json.gz) | [Log](raw/quad233-check.log.gz) | solo | 256 | 252 | 0 | 0 | 0 | 0 | 38,895,616 | 0 |
| [AVX-512 VNNI](raw/quad233-check.json.gz) | [Log](raw/quad233-check.log.gz) | plain | 68 | 1 | 0 | 1 | 62 | 60 | 38,895,616 | 0 |
| [AVX-512 VNNI](raw/quad233-check.json.gz) | [Log](raw/quad233-check.log.gz) | tuned | 68 | 1 | 0 | 1 | 62 | 60 | 38,895,616 | 1 |
| [AVX2](raw/quad233-avx2.json.gz) | [Log](raw/quad233-avx2.log.gz) | solo | 256 | 252 | 0 | 0 | 0 | 0 | 38,895,616 | 0 |
| [AVX2](raw/quad233-avx2.json.gz) | [Log](raw/quad233-avx2.log.gz) | plain | 69 | 2 | 1 | 0 | 62 | 57 | 38,895,616 | 0 |
| [AVX2](raw/quad233-avx2.json.gz) | [Log](raw/quad233-avx2.log.gz) | tuned | 68 | 1 | 0 | 1 | 62 | 60 | 38,895,616 | 1 |
| [256-bit VNNI](raw/quad233-vl.json.gz) | [Log](raw/quad233-vl.log.gz) | solo | 256 | 252 | 0 | 0 | 0 | 0 | 38,895,616 | 0 |
| [256-bit VNNI](raw/quad233-vl.json.gz) | [Log](raw/quad233-vl.log.gz) | plain | 68 | 1 | 0 | 1 | 62 | 60 | 38,895,616 | 0 |
| [256-bit VNNI](raw/quad233-vl.json.gz) | [Log](raw/quad233-vl.log.gz) | tuned | 69 | 2 | 1 | 0 | 62 | 57 | 38,895,616 | 1 |

The serial traces also allow a comparison across CPU settings. Each concurrent run must match its own serial reference. Cross-setting agreement is optional.

| Serial control | IDs, text and stops vs AVX-512 | All score digests vs AVX-512 |
| --- | --- | --- |
| AVX2 | Match | Match |
| 256-bit VNNI | Match | Match |
