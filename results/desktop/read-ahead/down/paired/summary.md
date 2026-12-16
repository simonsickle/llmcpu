# Paired CPU measurements for GPT-OSS

[Method](README.md) · [Raw captures](raw/) · [Full summaries](manifest.json)

Each comparison starts the normal layer reader and the deferred reader in separate processes. Every launch starts with zero resident model pages. The second request runs on the same server without prompt reuse. The tiny prompt serves as a no-dispatch control. The times include no internal advice clocks.

An eight-pair extension includes the first four pairs. Only the longest verified series per question appears here. The times in seconds are medians of the individual launch intervals. Ratios divide the ordinary time by the candidate time within each pair. The wins column counts shorter candidate launch-to-last intervals.

| Prompt | Pairs | Ordinary s | Deferred s | Launch to last | Wins | Ordinary first | Deferred first | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [code](raw/demand75-pairs8-code.json.gz) | 8 | 2.827 | 3.012 | 0.918× | [3/8](raw/demand75-pairs8-code.log) | 0.918× | 0.890× | 0.915× |
| [short](raw/demand75-pairs8-short.json.gz) | 8 | 2.810 | 2.959 | 0.933× | [3/8](raw/demand75-pairs8-short.log) | 1.143× | 0.770× | 0.985× |
| [tiny](raw/demand75-pairs8-tiny.json.gz) | 8 | 2.628 | 2.665 | 1.022× | [5/8](raw/demand75-pairs8-tiny.log) | 1.081× | 0.887× | 0.979× |

## Other paired intervals

Launch includes setup and prompt tokenization. Request times start after those steps. After-first time counts the rest of the stream.

| Prompt | Setup | Launch to first | Request to first | Request to last | After first | Repeat to first | Repeat to last | Repeat after first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 0.917× | 0.926× | 1.016× | 1.008× | 0.839× | 1.025× | 0.974× | 1.016× |
| short | 0.800× | 0.967× | 1.021× | 0.966× | 0.877× | 1.078× | 1.029× | 1.024× |
| tiny | 1.040× | 0.932× | 0.995× | 1.045× | 1.058× | 1.029× | 1.115× | 1.128× |

## I/O costs

Values are medians of within-pair differences, deferred minus ordinary. Reads count bytes attributed to the server. Advice counts requested logical payload. These are different quantities. Major faults include the launch and first request.

| Prompt | Through ready MiB | Through first MiB | First major faults | First advised MiB | Repeat reads MiB | Repeat advised MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| code | +0.00 | +0.00 | -26.00 | +0.00 | +0.00 | +0.00 |
| short | +0.00 | +0.00 | -21.00 | +0.00 | +0.00 | +0.00 |
| tiny | +0.00 | +0.00 | +6.50 | +0.00 | +0.00 | +0.00 |
