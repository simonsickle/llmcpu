# Qwen2.5 1.5B with one, two or four CPU slots

[Method and examples](README.md) · [Measurements](captures.json) · [Workloads](cases.py) · [Build](build.json) · [Native checks](native.log)

A runs one slot, B runs two tuned slots, C runs four ordinary slots and D runs four tuned slots. Each uses the same mapped weights, three workers and 256 positions per slot.

## Agreement with one slot

Within each CPU setting, B, C and D matched A on prompt IDs, generated IDs, text, stop reasons and every pre-sampling vocabulary score digest. Each FP32 count covers one setting. The last three columns count generation calls with both inputs in B or all four inputs in C and D. They exclude the initial prompts.

| CPU path | Log | Queue | Requests | Input tokens | Outputs | EOS | FP32 scores | B width 2 | C width 4 | D width 4 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [AVX-512 VNNI](raw/multi249-check.json.gz) | [Log](raw/multi249-check.log.gz) | balanced | 4 | 307 | 256 | 0 | 38,895,616 | 124 | 62 | 62 |
| [AVX-512 VNNI](raw/multi249-check.json.gz) | [Log](raw/multi249-check.log.gz) | mixed | 8 | 323 | 48 | 4 | 7,292,928 | 11 | 4 | 4 |
| [AVX2](raw/multi249-avx2.json.gz) | [Log](raw/multi249-avx2.log.gz) | balanced | 4 | 307 | 256 | 0 | 38,895,616 | 124 | 62 | 62 |
| [AVX2](raw/multi249-avx2.json.gz) | [Log](raw/multi249-avx2.log.gz) | mixed | 8 | 323 | 48 | 4 | 7,292,928 | 11 | 3 | 3 |
| [256-bit VNNI](raw/multi249-vl.json.gz) | [Log](raw/multi249-vl.log.gz) | balanced | 4 | 307 | 256 | 0 | 38,895,616 | 124 | 62 | 62 |
| [256-bit VNNI](raw/multi249-vl.json.gz) | [Log](raw/multi249-vl.log.gz) | mixed | 8 | 323 | 48 | 4 | 7,292,928 | 11 | 4 | 4 |

The balanced reference comes from the [fixed-length server run](../../../avx512/q4-decode/four-inputs/serve/summary.md). The mixed reference uses [the earlier command](../two/summary.md). The current commands allow natural stops in both queues.

The one-slot controls also matched the earlier IDs, text, stops and score digests.
