# CPU inference measurements

TinyLlama 1.1B Chat reached **52.2 single-token forward passes per second** with Q4 on four threads. That is a median 6.44× gain against this runner's SIMD FP32 path. It was close to llama.cpp in the same precision class. The best median gain over FP32 was 9.69× on the 15M model. These tests do not support a 1,000× claim.

| Model | Threads | Bits | FP32 tok/s | Assembly tok/s | Gain vs FP32 | llama.cpp tok/s | Top-1 matches |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stories 15M | 1 | 8 | 384.60 | 2,452.79 | 6.81× | 1,001.83 | 126/128 |
| Stories 15M | 1 | 4 | 385.93 | 3,835.38 | 9.69× | 1,420.58 | 115/128 |
| Stories 110M | 4 | 8 | 70.23 | 277.11 | 4.38× | 270.57 | 95/96 |
| Stories 110M | 4 | 4 | 67.33 | 496.65 | 7.30× | 509.06 | 92/96 |
| TinyLlama 1.1B | 4 | 8 | 7.89 | 29.95 | 3.78× | 29.09 | 30/32 |
| TinyLlama 1.1B | 4 | 4 | 8.08 | 52.23 | 6.44× | 49.42 | 27/32 |

The smallest model's packed projections fit inside the reported L3. Its FP32 projections exceed that cache. That helps explain why the speedup shrinks for larger models. The 110M Q4 result fell slightly behind llama.cpp. On both larger models the gaps between engines were small relative to trial variation. [Independent greedy generations](results/examples.txt) show how the same prompt can diverge between precisions.

All three versions answered the France question correctly. Q4 gave the correct sum of 7 and 5, then continued with incorrect arithmetic. Even FP32 gave an inaccurate explanation of sky color. These examples are unedited model outputs, capped at 40 new tokens. The [generation timings](results/examples-timing.txt) include token selection and output handling. They are separate from the forward-pass benchmark.

## Method

The machine was a Linux KVM guest on AMD EPYC 9V74 with five visible vCPUs, a quota of four CPU equivalents, 32 MiB reported L3 and 16 GiB of memory. GCC 14.2 compiled C with `-O3 -std=gnu11 -fopenmp -fno-math-errno -march=native -mprefer-vector-width=512`. No GPU was used. Threads were unpinned. The VM is noisy, so small leads can reverse across runs.

Each row shows medians from five warm trials. The speedup column is the median of the five paired ratios. FP32 and quantized timings alternate order, with the same thread count, model, prefix, KV precision and context positions. FP32 uses a compiler-vectorized OpenMP SIMD reduction. The timed region includes activation quantization, transformer layers, KV writes and the full vocabulary projection at each position. It excludes mapping, packing, tokenizer, sampling and printing. The prefix follows FP32 greedy choices after the prompt, including positions after an EOS if reached. Thus these rates measure single-token forward passes, not interactive request latency.

The external column is the median of five CPU-only llama-bench trials on [llama.cpp b5046](https://github.com/ggml-org/llama.cpp/releases/tag/b5046) built from source in Release mode with GGML_NATIVE enabled. Both engines used the same source weights, number of threads and generation lengths. The external test uses llama-bench's synthetic token IDs, FP16 KV cache and pure Q8_0 or Q4_0 quantization. This runner uses FP32 KV, FP32 input embeddings, its own scaling and known token sequences. It is an engine-level comparison. No equivalence in numerical quality or universal lead is implied. No GPU baseline was measured.

Top-1 agreement measures how often the next-token argmax matched FP32 on this fixed prefix. The raw [summary](results/summary.csv) also includes mean KL divergence in nats and total variation distance over the full vocabulary. These short checks cannot establish general task quality. A single different choice can change the rest of a generated response.

## Prompt processing

The TinyLlama prompt `A small bird flew away from its nest and landed on a branch near the river. What might it do next?` comprised 26 tokens including BOS. Four threads, five paired trials, no vocabulary projection. All KV cache entries for all 22 layers matched serial execution byte for byte.

| Precision | Serial tokens/s | Grouped tokens/s | Median paired gain |
|---|---:|---:|---:|
| [INT8](results/prefill.txt) | 32.50 | 96.98 | 2.97× |
| [Q4](results/prefill4.txt) | 54.18 | 138.24 | 2.58× |

## Matrix projections

[Microbenchmarks](results/micro.csv) time repeated projections of the same matrix, one thread, seven samples after calibration. For 5,632 × 2,048, INT8 took 151.75 µs in assembly versus 720.90 µs with the portable C loop over the same packed codes. Q4 took 86.89 µs. These hot measurements can benefit from cache reuse. They do not predict a full decoder's token rate.

A dense billion-parameter model must read roughly 1 GB of INT8 projection data per new token when the weights exceed cache. At 30 tokens/s that is already around 30 GB/s. A 1,000× improvement at fixed work would require a drastic change in memory traffic, hardware or the computation itself.

## Reproduction

From the project root, run the setup in README.md, including optional weights. Save raw samples before rerunning if you want to keep the originals. For the external comparison, obtain the b5046 source archive from GitHub (tar.gz SHA-256 `694c69e7975a5950797e068d896c1fbafc45269c03164a64ae49754273eb5e4d`). Use Python with NumPy, sentencepiece, PyYAML and tqdm. Allow roughly 7 GB of extra space for the temporary GGUF files.

```bash
root=/path/to/llama.cpp-b5046
cmake -S "$root" -B "$root/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build "$root/build" --target llama-bench llama-quantize -j4
make build/bench
build/bench >results/micro.csv
scripts/measure.sh
for m in stories15M stories110M tinyllama; do
  scripts/compare.sh "$root" "$m" /tmp/ggufs
done
python3 scripts/summarize.py >results/summary.csv
for p in q8 q4; do
  build/llm "models/tinyllama.$p" models/tokenizer.bin prefill \
    'A small bird flew away from its nest and landed on a branch near the river. What might it do next?' 32 4 5
done
scripts/examples.sh
```
