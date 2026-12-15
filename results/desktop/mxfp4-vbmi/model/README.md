# GPT-OSS 20B with AVX-512 VBMI

The [experimental patch](../candidate.patch) uses byte permutations to decode the mapped MXFP4 expert rows when an expert has one or two input vectors. The control uses the same mapped weights and the same binary with that option off. Both use the existing AVX-512 VNNI arithmetic. See the [native tests](../README.md) and [model protocol](protocol.md).

This run used AMD EPYC 9V74 80-Core Processor under Linux, three workers on logical CPUs 0, 2, 4, and zero GPU layers. No GPU was timed.

This stage checks numerical equivalence. No warm generation timing is included.

## Numerical comparisons

Each row compares three processes. The original b13171 checker, the accelerated mapped control and the same accelerated checker with VBMI enabled must agree on the input IDs, all greedy winners and SHA-256 of every FP32 score vector. The full stream must also match the [published independent reference](../../avx512/gpt-oss-20b-layouts.json).

| Report | Test | Prefix | Scored positions | FP32 values per arm | Observed widths | Score digest prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [mxvbmi52-step](raw/mxvbmi52-step.json) | step | 32 | 16 | 3,217,408 | x1 + x2 | deaf7722ecb13fed |
| [mxvbmi52-full](raw/mxvbmi52-full.json) | full | 0 | 456 | 91,696,128 | x1 + x2 | 64d064938733a3c8 |

A prefix produces only its last output. The step and history checkers compare the subsequent positions. The full check collects every output of all nine chunks. Each checked position covers 201,088 scores. These workloads overlap.

x1 and x2 identify one and two activation vectors routed to the same expert. The runtime logs each selected width once per process. Those markers establish dispatch, without counting calls. Only the full check requires both widths. Shorter prompts may exercise x1 alone. Every candidate run must reach x1, and the two controls must produce no VBMI markers.

## Evidence

The [manifest](manifest.json) binds the raw reports, launch journals, helpers, model and executables by SHA-256. The archive keeps the original JSON files. A replay rebuilds the launch records in order and checks their digests. Generation and history refer to the exact report files they used.

| Component | SHA-256 |
| --- | ---: |
| checker | 3faa06b61c6f47866ac8076c5a7ff61025576861b7572dffbb15f479b25562ab |
| reference | c55f4edd203907fb8c3a310a4764e480faac8a2702c26674c517305adb9162c5 |
| server | 98a349a32f9ebae31fb5eae6e87beb054ac383fe8273917f9f6f086342c87ee1 |
| model | 27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901 |

From this directory, run the following offline checks with Python 3.11 or newer.

~~~bash
python3 -BS report.py
python3 -BS fixtures.py
python3 -BS test_runner.py
python3 -BS test_report.py
~~~
