# Qwen3 0.6B scores through the Microsoft x64 calling convention

[Method](README.md) · [Capture hashes](captures.json) · [Linux server builds](link.json)

Each check compares the GCC attention code with a GCC caller using Windows-targeted instructions. Both servers run on Linux. Token and score counts are per server. The final two columns count distinct prompt operations observed in each process.

| Dispatch | Transcript | Input IDs | Output IDs | FP32 scores | GCC | Microsoft x64 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/abi119-check.json.gz) | [Log](raw/abi119-check.log.gz) | 6,656 | 12 | 1,823,232 | 5 | 5 |
| [AVX2 control](raw/abi119-avx2.json.gz) | [Log](raw/abi119-avx2.log.gz) | 6,656 | 12 | 1,823,232 | 0 | 0 |

Each row matched the model decisions and full score digests of its corresponding [Linux reduction](../../../both/serve/summary.md) and [earlier Windows object](../../../../windows/serve/summary.md) controls. These tests establish score parity on the listed inputs. Native Windows speed remains unmeasured.
