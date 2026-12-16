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
