# Qwen3 score checks across two CPU dispatch settings

[Offline comparison](compare.py) · [AVX2-only build](../../kv-wide/four/rebuild/README.md)

Each row uses one Linux executable on an AMD EPYC 9V74. The automatic run can use AVX-512 VNNI. The second run disables AVX-512 and VNNI at runtime. Every complete pre-sampling score vector had the same SHA-256 digest in the two runs. Input IDs, cache work, generated IDs, text and stop metadata where available also matched. Each vector contains 151,936 FP32 values.

| Experiment | Paths | Requests per path | Vectors per path | Matched FP32 values per path |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3 4B warmed prefix](../../kv-wide/four/serve/summary.md) | 3 | 4 | 68 | 10,331,648 |
| [Qwen3 0.6B uncached prefill](../prompt-attention/serve/summary.md) | 2 | 3 | 12 | 1,823,232 |
| [Qwen3 0.6B key transpose](../prompt-attention/pack/serve/summary.md) | 2 | 3 | 12 | 1,823,232 |

All runs use three workers on logical CPUs 0, 2 and 4. On 4B the paths are ordinary attention, paired attention and pairing with prefetch. On 0.6B the first experiment compares the original products with wider products. The second uses the wider products in both arms and requests a vectorized key transpose in one. The AVX2 controls must show no wide attention markers.

The separate AVX2-only build checks instruction selection in the native code. Testing software controls on this host leaves actual AVX2-only hardware and other compilers unmeasured.

## Verify offline

Use Python 3.11 or newer from the repository root. The command runs the three archive checkers, verifies the hashes of the six original score reports and compares the traces across CPU settings. It needs no model or executable.

~~~bash
python3 -BS results/desktop/avx512/attention-scores/compare.py
~~~
