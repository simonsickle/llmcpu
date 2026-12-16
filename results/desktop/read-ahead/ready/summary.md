# GPT-OSS 20B and mixed-residency scheduling

[Method](README.md) · [Statistics](captures.json) · [Build](build.json) · [Source hashes](launch.sha256)

[Scored runs](raw/ready138-check.json.gz) · [Console](raw/ready138-check.log.gz)

Three settings matched the historical input and output ID hashes on both requests. Every setting produced the same 3,217,408 FP32 scores across the two eight-token responses. The ordinary reader reports selected bytes and hints only. The other two also classify the selected weights before the first projection in each layer.

| Mode | Stage | Routes | All warm | None ready | Mixed | Steps with a mix | Reordered | Ready experts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| observe | First token | 24 | 0 | 24 | 0 | 0 | 0 | 0 |
| observe | First request, decode | 168 | 47 | 2 | 119 | 7 | 0 | 479 |
| observe | Repeat, all tokens | 192 | 192 | 0 | 0 | 0 | 0 | 768 |
| active | First token | 24 | 0 | 24 | 0 | 0 | 0 | 0 |
| active | First request, decode | 168 | 47 | 2 | 119 | 7 | 119 | 479 |
| active | Repeat, all tokens | 192 | 192 | 0 | 0 | 0 | 0 | 768 |

Each route selects four experts. The first request has seven decode steps after its first token. The timing gate requires at least 24 mixed layer selections out of 168 and at least three steps with a mix in **each** instrumented run. Neither the first token nor the repeat counts toward the gate.

**The gate opened.** The score checks establish eligibility. Timing results are pending.
