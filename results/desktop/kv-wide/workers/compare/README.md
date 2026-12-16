# Do the default CPU decisions agree across worker counts?

These are the default arms of [the placement study](../summary.md) and the earlier [three-worker comparison](../../raw/kvdirect65-check-qwen3-0.6b.json.gz). Each arm uses Qwen3 0.6B Q8_0, the same input token IDs, mapped weights, FP16 KV storage and the same 256-token prefill boundaries. The earlier run retained two complete prompt blocks after removing a five-token tail from a short control. The newer runs began at the 2,048-token input.

Each input has one final prompt decision and 16 continuation decisions. The table includes a decision only if both previous token histories match exactly. It includes the first different winner and excludes all later rows. Decision zero comes from the last prompt token.

| Workers | Prefix | Decisions compared | Prompt hash equal | Continuation hashes equal | First different winner, three → other |
| --- | ---: | ---: | --- | ---: | --- |
| [3 vs 1](../raw/kvmulti73-1-check.json.gz) | 2,048 | 17/17 | Yes | 0/16 | None |
| [3 vs 1](../raw/kvmulti73-1-check.json.gz) | 3,584 | 17/17 | Yes | 1/16 | None |
| [3 vs 2](../raw/kvmulti73-2-check.json.gz) | 2,048 | 17/17 | Yes | 0/16 | None |
| [3 vs 2](../raw/kvmulti73-2-check.json.gz) | 3,584 | 17/17 | Yes | 0/16 | None |
| [3 vs 4](../raw/kvmulti73-4-check.json.gz) | 2,048 | 17/17 | Yes | 0/16 | None |
| [3 vs 4](../raw/kvmulti73-4-check.json.gz) | 3,584 | 17/17 | Yes | 1/16 | None |

A hash covers all 151,936 FP32 values before sampling. A different hash shows that some bytes changed. It cannot show the magnitude of the numerical change. The worker count can change how partial sums are divided and reduced. This is why every kernel comparison uses its own baseline and independent checker at the same worker count.

Verify from this directory with Python 3.11 or newer. No model files are needed.

~~~bash
python3 -BS compare.py --check
python3 -BS test_compare.py
~~~
