# Repacked Q4_K on the CPU server

All 2,560 delivered token IDs from 64 uncached requests matched the client streams. The two settings agreed on every output ID and text digest for each prompt and model. The first 32 IDs of each longer PP15 completion also matched the shorter completion.

Milliseconds are arm medians in **prior / x16** order. Speedups are medians of matched prior time divided by x16 time. Parentheses count faster pairs. A value below 1× means a slower request.

## Warm requests

| Model | Input → output | Server prompt | First ID | After first | Total | Total speedup | After-first speedup | p95 gap | Worst gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [Qwen2.5 1.5B](requests-qwen2.5-1.5b.json) | 15 → 32 | 104.8 / 114.2 | 107.2 / 117.6 | 994.4 / 889.5 | 1103.3 / 1006.2 | 1.058× (2/4) | 1.082× (2/4) | 38.5 / 34.4 | 46.7 / 34.4 |
| [Qwen2.5 1.5B](requests-qwen2.5-1.5b.json) | 15 → 64 | 125.7 / 128.4 | 127.1 / 129.6 | 1996.4 / 1679.9 | 2122.4 / 1814.5 | 1.167× (3/4) | 1.184× (3/4) | 37.4 / 36.1 | 184.6 / 45.2 |
| [Qwen2.5 1.5B](requests-qwen2.5-1.5b.json) | 128 → 32 | 616.0 / 640.3 | 618.1 / 641.1 | 993.1 / 1025.8 | 1630.1 / 1733.1 | 0.980× (2/4) | 1.012× (2/4) | 42.3 / 43.2 | 110.5 / 45.2 |
| [Qwen3 4B](requests-qwen3-4b.json) | 15 → 32 | 362.6 / 352.0 | 368.8 / 354.6 | 2500.8 / 2189.4 | 2858.4 / 2524.8 | 1.103× (3/4) | 1.098× (3/4) | 96.7 / 83.4 | 99.3 / 87.6 |
| [Qwen3 4B](requests-qwen3-4b.json) | 15 → 64 | 327.9 / 337.6 | 331.5 / 339.6 | 4829.8 / 4778.1 | 5160.2 / 5130.4 | 1.052× (2/4) | 1.062× (2/4) | 91.5 / 94.5 | 100.7 / 175.3 |
| [Qwen3 4B](requests-qwen3-4b.json) | 128 → 32 | 1715.4 / 1670.3 | 1718.9 / 1673.2 | 2385.9 / 2303.4 | 4221.3 / 4117.7 | 1.016× (2/4) | 1.058× (3/4) | 91.8 / 98.9 | 106.3 / 103.7 |

The client clock starts before sending prompt text to the local streaming endpoint. After first spans the first token ID to HTTP completion. The final two columns show the median of each request’s 95th-percentile and maximum inter-token gaps. IDs in one event share a timestamp. The JSON retains individual gaps, server decode timing for 31 or 63 steps and results by launch order.

## First request per process

| Model | Ready | Launch to first ID | Launch to complete | Complete speedup |
|---|---:|---:|---:|---:|
| Qwen2.5 1.5B | 475.9 / 452.7 | 607.3 / 629.5 | 1554.5 / 1551.0 | 1.099× (3/4) |
| Qwen3 4B | 1259.4 / 1530.4 | 1665.1 / 1977.3 | 4483.0 / 4864.4 | 0.993× (2/4) |

Each arm starts a new CPU process with server warmup disabled. The first 15 → 32 request warms that process before the three rotated warm cases. Launch timing includes readiness and fixture tokenization calls. Hashing the GGUF before the study can warm the OS page cache. The trial measures process startup and excludes shutdown.

## Controls

Each pair uses the same Linux executable, GGUF, three workers on CPUs 0, 2 and 4, one slot, 4,096 context tokens, zero GPU layers, greedy sampling, fixed length and no draft, prompt cache or checkpoints. The two launch orders alternate in ABBA and BAAB blocks. Each pair shares one request order. The only kernel switch is `LLMCPU_Q4_REPACK_GEMV`, unset for prior and `1` for x16. Both repacked arms must emit the AVX-512 VNNI GEMV and GEMM markers. The x16 marker must appear only in the enabled process. Markers identify a process path and do not count calls.

Mapped controls for [Qwen2.5 1.5B](mapped-qwen2.5-1.5b.json) and [Qwen3 4B](mapped-qwen3-4b.json) used PP15 → 32 twice in each of two processes. Both settings retained the raw Q4_K path, with matching IDs within each layout. These controls carry no speed claims. Different layouts may produce different outputs.

An earlier check rejected the first mapped launch of each model. It required the row-kernel marker even though PP15 used the AVX-512 tiled path. The corrected audit requires the tiled 128 × 256 FMA marker with tail 2, raw GEMV and no packed or x16 markers. Both complete controls were rerun, using the same audit as the paired trials. The [regression test](test_audit.py) checks that a row-only trace still fails. The rejected launches produced no timing reports.

## Reproduce

The original Linux build used llmcpu revision `567c6bc` with llama.cpp b13171 on an AMD EPYC 9V74 VM. Use Python 3.11 or later. Verify this directory offline with the following commands.

~~~sh
sha256sum -c SHA256SUMS
python3 -BS audit.py --server-sha256 6360aff9784a118745dda15137524e9ba36d9f2b3aedc2ca5d6e17ded2fff9b4 ./*.json
python3 -BS test_audit.py
~~~

To collect fresh pairs, place these scripts in the llmcpu checkout under `results/desktop/repacked-q4/requests`. Use a Linux build with the x16 path, the named local GGUFs, AVX-512 VNNI and otherwise idle CPUs. Run these commands from the repository root using new output names.

~~~sh
R=results/desktop/repacked-q4/requests
taskset -c 0,2,4 python3 -BS "$R/run.py" qwen2.5-1.5b --rounds 4 --out requests-qwen2.5-1.5b.json
taskset -c 0,2,4 python3 -BS "$R/run.py" qwen2.5-1.5b --mapped-guard --out mapped-qwen2.5-1.5b.json
taskset -c 0,2,4 python3 -BS "$R/run.py" qwen3-4b --rounds 4 --out requests-qwen3-4b.json
taskset -c 0,2,4 python3 -BS "$R/run.py" qwen3-4b --mapped-guard --out mapped-qwen3-4b.json
~~~
