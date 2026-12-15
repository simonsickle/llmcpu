# Long prompts in the standalone BF16 engine

These runs use Qwen2.5 Instruct in BF16 with its full vocabulary and no draft model. We compared the [previous standalone engine](https://github.com/simonsickle/llmcpu/commit/3dffe9f5f404c7c17a74502571e23dd0ae2cbf8b04b5e66fc270fbecb4d0d600), the updated engine and the CPU build of [llama.cpp v1.1.1](https://github.com/ggml-org/llama.cpp/tree/v1.1.1) on the same GGUF. The desktop GGUF runner uses a different llama.cpp revision and has its own [benchmarks](../desktop/avx512.md).

The new engine processed prompts **14.1% faster on 0.5B and 10.8% faster on 1.5B** than its predecessor by median paired throughput. It won 11 of 12 comparisons. Native llama.cpp still led on the combined prompt workload for both models. During generation the standalone engine achieved **1.46× and 1.40×** the reference throughput. Those generation gains were already present in the earlier engine. Generation on 1.5B was 4.4% slower in the median pair against the previous build.

## Throughput

Rates are tokens/s. A paired ratio above 1 means the new engine was faster. Parentheses give its wins out of six rounds. Each round ran all three binaries, with each possible order used once. The JSON files include all samples, settings, binary and model hashes, a digest of the prompt file and a digest of each output token sequence.

| Model | Phase | Previous | Current | llama.cpp | vs previous | vs llama.cpp |
|---|---|---:|---:|---:|---:|---:|
| [0.5B](q05-prefill.json) | Prefill | 319.01 | 346.80 | 364.28 | 1.141× (6/6) | 0.958× (1/6) |
|  | Decode | 40.42 | 38.81 | 26.88 | 0.998× (3/6) | 1.463× (6/6) |
| [1.5B](q15-prefill.json) | Prefill | 98.75 | 107.66 | 120.60 | 1.108× (5/6) | 0.905× (0/6) |
|  | Decode | 14.30 | 14.26 | 9.75 | 0.956× (2/6) | 1.398× (6/6) |

Here is the same prompt work split by length. Each input included one more ID than the prefill length. All three runners process that final prompt token as part of the first generation step.

| Model | Prefill length | Previous | Current | llama.cpp | vs previous | vs llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| 0.5B | 128 | 347.86 | 369.97 | 361.92 | 1.093× (5/6) | 1.004× (3/6) |
|  | 512 | 333.42 | 365.89 | 375.82 | 1.124× (6/6) | 0.946× (2/6) |
|  | 1024 | 305.45 | 339.19 | 354.90 | 1.155× (5/6) | 0.958× (1/6) |
| 1.5B | 128 | 101.31 | 109.92 | 121.31 | 1.073× (4/6) | 0.913× (0/6) |
|  | 512 | 99.15 | 110.71 | 124.05 | 1.191× (4/6) | 0.902× (2/6) |
|  | 1024 | 94.92 | 103.11 | 118.85 | 1.096× (5/6) | 0.886× (0/6) |

Each invocation read a [deterministic prompt file](../../scripts/bench_qwen_prefill.py) built by repeating the public validation IDs. It ran all three lengths twice with 12 greedy tokens per input. Each model therefore produced 1,296 generated IDs across its three engines and six rounds. Repeated inputs count each time. All outputs matched their corresponding reference IDs. We used one Linux AMD EPYC 9V74 VM with three workers on logical CPUs 0, 2 and 4. AVX-512 BF16, VNNI and VBMI were available. No GPU was involved.

The first table divides total tokens by total measured time for each phase of a round, then takes the median across rounds. The paired ratios are medians of the ratios within rounds. The largest input contributes more tokens to the aggregate. Model loading, prompt construction and tokenization are outside these throughput measurements.

Setup took longer in this run. Median setup time rose from 0.24 to 0.33 seconds for 0.5B and from 0.56 to 0.91 seconds for 1.5B. Including startup, both repetitions of all three prompts, generation and shutdown, the new engine took a median 11.93 and 37.00 seconds per invocation. Those complete runs were 1.10× and 1.08× faster than before by median paired time. The corresponding ratios against llama.cpp were 1.06× and 0.95×. A short one-off request may see a different tradeoff.

## What changed

* A [prompt pass](../../src/qwen/engine.hpp) with no requested logits stops as soon as the last layer has written its keys and values. The rest of the final layer would feed only an unused output. Scoring and generation still run the full network.
* [Attention](../../src/qwen/compat.hpp) transposes complete key blocks before widening the FP16 values. Two or four queries reuse a value vector while keeping separate FP32 sums. A partial causal tile uses each query's own limit.
* [Compressed projections](../../src/qwen/bf16.S) can use AVX-512 VBMI byte lookups with a repeated dictionary. Other CPUs use masked shuffles. Target activation storage is cache-line aligned and the Q4 proposal network no longer reserves that unused buffer.

## Accuracy and cache checks

[The cache fixture](../../tests/qwen_prefill.cpp) runs the same prompt with and without computing the intermediate logits. It compares the complete FP16 key and value buffers, then all 151,936 next-token FP32 scores. The [40 comparisons](prefill-kv.json) cover lengths 1, 16, 48, 64 and 128 for both models in both target and draft roles, on AVX2 and AVX-512. All were identical. Each draft was compared with its own full-computation control.

The updated CPU build reproduced these stored results using four workers. The single-token and grouped modes have different reduction orders. Each mode is compared with its corresponding reference. In the 416-position tests every logit matched and the maximum absolute error was zero. The longer runs checked 582 positions with groups of 512 and another 292 with groups of 257.

| Model | Single-token math | Grouped math | Longer prefixes | AVX2 cross-check |
|---|---|---|---|---|
| 0.5B | [416 positions](q05-quality.json) | [416 positions](q05-grouped.json) | [874 positions](q05-context.json) | [Both modes](q05-avx2.json) |
| 1.5B | [416 positions](q15-quality.json) | [416 positions](q15-grouped.json) | [874 positions](q15-context.json) | [Both modes](q15-avx2.json) |

## Reproduce

Follow the [Qwen setup](../../README.md#run-qwen25). Save the earlier `build/qwen` executable in `build/bf-before/qwen` before rebuilding. Omit `--previous` for a two-way comparison. Choose an available CPU mask on your system.

```bash
scripts/build_reference.sh
make -j4 qwen qwen-avx2 check-bf check-avx2 build/check-prefill build/check-prefill-avx2
for model in q05 q15; do
    for test in check-prefill check-prefill-avx2; do
        OMP_NUM_THREADS=4 build/$test models/$model/bf16.gguf tests/qwen/validation.ids
        OMP_NUM_THREADS=4 build/$test models/$model/bf16.gguf tests/qwen/validation.ids draft
    done
    OMP_PROC_BIND=close OMP_PLACES=threads taskset -c 0,2,4 \
      python3 scripts/bench_qwen_prefill.py models/$model/bf16.gguf \
      --previous build/bf-before/qwen --threads 3 --rounds 6 --repeat 2 \
      --positions 128 512 1024 --steps 12 --out local-runs/$model-prefill.json
done
```
