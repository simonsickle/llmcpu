# GPT-OSS 20B prompt processing on three CPU workers

[Method](README.md) · [Build](build.json) · [Native checks](native.log) · [Statistics](captures.json)

A uses the normal mapped MXFP4 path. B permits the three-row kernel for experts with at least 32 positions. All corresponding outputs matched on token IDs and text digests within each CPU path. Score checks matched at every generated position. Totals cover one setting, including warm-up. First use identifies the prompt length at which the server first reported B’s kernel.

| Run | Log | Requests | Input IDs | Output IDs | FP32 values checked | First use |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [AVX-512 check](raw/mx205-check.json.gz) | [Log](raw/mx205-check.log.gz) | 3 | 911 | 24 | 4,826,112 | 128 |
| [AVX2 check](raw/mx205-avx2.json.gz) | [Log](raw/mx205-avx2.log.gz) | 2 | 272 | 4 | 804,352 | None |
