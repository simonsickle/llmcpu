# Linux output-hint results

Checker SHA-256 `a8b0789409e8e391a2997fee48525e1d06f15c06456a30b37f70486401eec6d9`

Server SHA-256 `47828233516766365ed61f3db5ca52cad44025cc08eef6afd98952afb6ba9919`

All three settings matched their pinned score references. The final column gives the requested logical byte count per enabled arm. The control issued no output hints.

| Score trial | Positions | FP32 scores per arm | Hint bytes |
| --- | ---: | ---: | ---: |
| [granite-moe-mapped-cold-decode](raw/granite-moe-mapped-cold-decode.json) | 12 | 589,860 | 41,290,200 |
| [granite-moe-mapped-nodrop-full](raw/granite-moe-mapped-nodrop-full.json) | 456 | 22,414,680 | 41,290,200 |
| [granite-moe-stream-gguf-cold-decode](raw/granite-moe-stream-gguf-cold-decode.json) | 12 | 589,860 | 41,290,200 |
| [granite-moe-stream-gguf-nodrop-full](raw/granite-moe-stream-gguf-nodrop-full.json) | 456 | 22,414,680 | 41,290,200 |

## Paired elapsed times

Each ratio uses control time divided by trial time in the same round. Above one favors the named trial. Parentheses count wins. The first three comparisons cover launch through the first complete response. TTFT starts at launch. The last two columns compare early to off.

| Trial | Early vs off | Early vs late | Late vs off | TTFT | Repeat |
| --- | ---: | ---: | ---: | ---: | ---: |
| [granite-moe-mapped-cold-tiny-6](raw/granite-moe-mapped-cold-tiny-6.json) | 1.018× (3/6) | 0.854× (1/6) | 1.144× (4/6) | 1.119× (4/6) | 1.114× (4/6) |
| [granite-moe-stream-gguf-cold-tiny-6](raw/granite-moe-stream-gguf-cold-tiny-6.json) | 1.050× (4/6) | 0.903× (2/6) | 1.096× (3/6) | 1.037× (3/6) | 1.155× (5/6) |

## Does launch order matter?

For each pair, half the rounds put the control earlier and half put the trial earlier. The two ratios are medians for those subsets. The last three columns cover all rounds. They show milliseconds saved from launch through the first answer. Negative values mean the trial took longer.

| Trial set | Trial vs control | Control earlier | Trial earlier | Median ms | Worst ms | Best ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| granite-moe-mapped-cold-tiny-6 | early vs off | 0.762× | 1.057× | +6.7 | -221.9 | +345.7 |
| granite-moe-mapped-cold-tiny-6 | early vs late | 0.869× | 0.838× | -87.5 | -301.2 | +69.6 |
| granite-moe-mapped-cold-tiny-6 | late vs off | 1.200× | 0.989× | +66.1 | -64.9 | +558.2 |
| granite-moe-stream-gguf-cold-tiny-6 | early vs off | 2.133× | 0.528× | +20.6 | -645.5 | +474.9 |
| granite-moe-stream-gguf-cold-tiny-6 | early vs late | 1.032× | 0.853× | -39.8 | -328.9 | +17.6 |
| granite-moe-stream-gguf-cold-tiny-6 | late vs off | 2.165× | 0.985× | +35.6 | -487.5 | +499.7 |

## Per-arm medians

Times are in seconds, except for the advice loop in milliseconds. I/O columns report cumulative process read bytes in MiB by the ready and first-answer samples. Ready follows the client’s tokenizer probe. A zero off-arm submission count can still have clock overhead.

| Trial | Arm | Setup | TTFT | Launch to finish | First request | Repeat | Ready MiB | Finish MiB | Major faults | Hint ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| granite-moe-mapped-cold-tiny-6 | off | 0.118 | 0.376 | 0.499 | 0.379 | 0.129 | 4.0 | 783.8 | 149.5 | 0.000 |
| granite-moe-mapped-cold-tiny-6 | early | 0.112 | 0.369 | 0.599 | 0.476 | 0.135 | 41.0 | 783.8 | 145.5 | 3.211 |
| granite-moe-mapped-cold-tiny-6 | late | 0.127 | 0.353 | 0.471 | 0.340 | 0.126 | 41.0 | 783.8 | 142 | 2.923 |
| granite-moe-stream-gguf-cold-tiny-6 | off | 0.129 | 0.254 | 0.439 | 0.308 | 0.125 | 60.5 | 710.2 | 26 | 0.000 |
| granite-moe-stream-gguf-cold-tiny-6 | early | 0.115 | 0.238 | 0.412 | 0.310 | 0.110 | 97.5 | 704.6 | 24 | 3.516 |
| granite-moe-stream-gguf-cold-tiny-6 | late | 0.119 | 0.239 | 0.396 | 0.281 | 0.114 | 97.5 | 704.6 | 24 | 2.947 |
