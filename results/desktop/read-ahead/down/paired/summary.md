# Paired CPU measurements for GPT-OSS

[Method](README.md) · [Raw captures](raw/) · [Full summaries](manifest.json)

Each comparison starts the normal layer reader and the deferred reader in separate processes. Every launch starts with zero resident model pages. The second request runs on the same server without prompt reuse. The tiny prompt serves as a no-dispatch control. The times include no internal advice clocks.

An eight-pair extension includes the first four pairs. Only the longest verified series per question appears here. The times in seconds are medians of the individual launch intervals. Ratios divide the ordinary time by the candidate time within each pair. The wins column counts shorter candidate launch-to-last intervals.

| Prompt | Pairs | Ordinary s | Deferred s | Launch to last | Wins | Ordinary first | Deferred first | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [code](raw/demand75-pairs4-code.json.gz) | 4 | 2.823 | 2.773 | 0.994× | [2/4](raw/demand75-pairs4-code.log) | 0.895× | 1.027× | 0.945× |
| [short](raw/demand75-pairs4-short.json.gz) | 4 | 2.756 | 2.663 | 1.053× | [2/4](raw/demand75-pairs4-short.log) | 1.143× | 0.914× | 1.001× |
| [tiny](raw/demand75-pairs4-tiny.json.gz) | 4 | 2.632 | 2.597 | 1.065× | [3/4](raw/demand75-pairs4-tiny.log) | 1.133× | 0.959× | 1.042× |

## Other paired intervals

Launch includes setup and prompt tokenization. Request times start after those steps. After-first time counts the rest of the stream.

| Prompt | Setup | Launch to first | Request to first | Request to last | After first | Repeat to first | Repeat to last | Repeat after first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 0.918× | 1.012× | 1.046× | 1.011× | 0.912× | 1.026× | 0.950× | 0.936× |
| short | 1.391× | 1.125× | 1.021× | 0.966× | 0.933× | 1.081× | 1.027× | 0.993× |
| tiny | 1.024× | 0.916× | 1.091× | 1.116× | 1.217× | 1.064× | 1.069× | 1.056× |

## I/O costs

Values are medians of within-pair differences, deferred minus ordinary. Reads count bytes attributed to the server. Advice counts requested logical payload. These are different quantities. Major faults include the launch and first request.

| Prompt | Through ready MiB | Through first MiB | First major faults | First advised MiB | Repeat reads MiB | Repeat advised MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| code | +0.00 | +0.00 | -18.00 | +0.00 | +0.00 | +0.00 |
| short | +0.00 | +0.00 | -29.00 | +0.00 | +0.00 | +0.00 |
| tiny | +0.00 | +0.00 | +3.00 | +0.00 | +0.00 | +0.00 |
