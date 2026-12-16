# Paired attention on AVX2 CPU profiles

The normal Linux x86-64 [attention test executable](../../../kv-wide/hint/build.json) ran under QEMU user mode 10.0.13. Both opt-in switches were set for all four processes. Each ran 180 worker chunks from the paired fixture and another 15 for each of four key and value layouts.

| QEMU CPU model | Automatic selection | `LLMCPU_AVX512=512` requested |
| --- | --- | --- |
| Haswell-v2 | [240 matches](emulated/Haswell-v2-automatic.log) | [240 matches](emulated/Haswell-v2-requested.log) |
| EPYC-Rome-v4 | [240 matches](emulated/EPYC-Rome-v4-automatic.log) | [240 matches](emulated/EPYC-Rome-v4-requested.log) |

All 960 chunks matched their reference bytes. Zero selected the AVX-512 path. The [same binary on a capable host](../../../kv-wide/hint/README.md) exercised both paired loops. These emulator runs test the dispatch decision under different CPUID results. They supply no physical Haswell or Rome measurements. QEMU reported five unsupported features on the Rome profile, retained in both transcripts.

## Reproduce

Run from the repository root with Python 3.11 or newer to verify the saved transcripts and their link to the native executable.

~~~bash
d=results/desktop/avx512/fallback/attention
(cd "$d/emulated" && sha256sum -c SHA256SUMS)
python3 -BS "$d/verify.py"
~~~

For a new test, follow the [native build and wide guard steps](../../../kv-wide/hint/README.md#verify-without-a-model) and keep the same shell. Run the driver with a QEMU user-mode executable supporting the two named CPU profiles.

~~~bash
bash results/desktop/avx512/fallback/attention/emulate.sh \
     "$(command -v qemu-x86_64)" "$work/guard/partial" "$work/emulated"
~~~

The driver requires an unused output directory and records the binary hashes before and after testing. A fresh build may have a different digest.
