# Qwen2.5 1.5B command times with two CPU slots

[Method and example](README.md) · [All measurements](captures.json) · [Workloads](cases.py) · [Build](build.json) · [Native checks](native.log)

A is one slot. B is the existing two-slot command. C adds `--tuned-ops` to B. All commands use three workers, mapped weights and 256 positions per slot.

## Agreement with one slot

On each recorded CPU path, B and C matched A on prompt and generated IDs, text, stop reasons and every pre-sampling score digest. Each FP32 count covers one setting. Paired calls are generation steps that processed both slots in the same graph. The tuned kernel marker appeared in C only.

| Check | Log | Queue | Prompts | Input tokens | Outputs | EOS | FP32 scores | Paired calls B | Paired calls C |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [AVX-512 VNNI](raw/serve230-check.json.gz) | [Log](raw/serve230-check.log.gz) | balanced | 2 | 223 | 128 | 0 | 19,447,808 | 63 | 62 |
| [AVX-512 VNNI](raw/serve230-check.json.gz) | [Log](raw/serve230-check.log.gz) | mixed | 8 | 323 | 48 | 4 | 7,292,928 | 11 | 11 |
| [AVX2](raw/serve230-avx2.json.gz) | [Log](raw/serve230-avx2.log.gz) | balanced | 2 | 223 | 128 | 0 | 19,447,808 | 62 | 62 |
| [AVX2](raw/serve230-avx2.json.gz) | [Log](raw/serve230-avx2.log.gz) | mixed | 8 | 323 | 48 | 4 | 7,292,928 | 11 | 11 |
| [256-bit VNNI](raw/serve230-vl.json.gz) | [Log](raw/serve230-vl.log.gz) | balanced | 2 | 223 | 128 | 0 | 19,447,808 | 62 | 62 |
| [256-bit VNNI](raw/serve230-vl.json.gz) | [Log](raw/serve230-vl.log.gz) | mixed | 8 | 323 | 48 | 4 | 7,292,928 | 11 | 11 |

The one-slot controls also matched the earlier prompt and output IDs, text, stop reasons and score hashes for both queues.
