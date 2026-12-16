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

**The gate opened.** All six fresh pairs count. The active runs had 119, 119, 119, 119, 119, 119 mixed decode routes in launch order.

[Paired timings](raw/ready138-time.json.gz) · [Console](raw/ready138-time.log.gz)

A uses the ordinary current-layer reader. B uses the active schedule. Times are separate medians in seconds. Ratios divide A by B. Above one favors B. The primary interval runs from receipt of the first token through receipt of the eighth on the first request.

| Interval | A s | B s | Paired median | B wins | A first | B first | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First, tokens 1 to 8 | 1.565 | 1.661 | 0.975× | 2/6 | 1.024× | 0.731× | 0.902× |
| Repeat, tokens 1 to 8 | 0.610 | 0.599 | 0.952× | 2/6 | 0.945× | 0.959× | 0.925× |
| Launch to first token | 1.444 | 1.756 | 1.066× | 4/6 | 1.326× | 0.638× | 1.023× |
| Launch to completion | 2.839 | 3.529 | 0.981× | 3/6 | 1.198× | 0.793× | 0.963× |
| First request | 2.187 | 2.405 | 0.926× | 2/6 | 1.059× | 0.878× | 0.941× |
| Repeat request | 0.694 | 0.692 | 0.981× | 1/6 | 0.974× | 0.988× | 0.935× |

First-request decode ratios in pair order were 1.024×, 0.731×, 0.584×, 1.301×, 0.955×, 0.995×.

| Median process counters | A | B |
| --- | ---: | ---: |
| First completion, MiB read | 5109.9 | 5109.9 |
| First completion, major faults | 115.0 | 108.0 |
| Repeat, MiB read | 0.0 | 0.0 |

The read counters include other server files. Host storage caches can remain warm. These small samples cover one raw input and one Linux machine.
