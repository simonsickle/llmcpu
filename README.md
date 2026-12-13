# llmcpu

CPU inference for Qwen2.5 Instruct 0.5B, 1.5B and 3B, TinyLlama 1.1B Chat and TinyStories on Linux x86-64. The [BF16 kernel](src/qwen/bf16.S) and [INT8 and Q4 kernels](src/dot.S) are handwritten assembly. C++ and OpenMP handle scheduling, attention and greedy decoding. The standalone engine runs without a GPU or llama.cpp.

## Benchmark tracker

<!-- begin measurements -->
First checkpoint, December 13, 2026. Warm single-stream decode in generated tokens per second on an [AMD EPYC 9V74 VM](results/bf16/machine.json), four threads and no GPU. Each row is one preliminary run. Workloads differ across rows.

| BF16 target | Workload | llama.cpp v1.1.1 | Direct | Verified | Exact output |
|---|---|---:|---:|---:|---:|
| Qwen2.5 0.5B | 8 chat prompts, 64 tokens each | 30.32 | 42.29 | 63.81 | 512/512 |
| Qwen2.5 1.5B | One input, 2,048 tokens, repetitive, with lookup | 10.13 | 13.13 | 57.68 | 2,048/2,048 |
| Qwen2.5 3B | One development prompt, 64 tokens | 7.98 | 8.87 | 13.53 | 64/64 |

[First measurements](results/bf16/pilot/) include raw timings and output IDs. The 1.5B output used only 56 distinct tokens. Its lookup rate is specific to repetition. Verified decoding uses a Q4 proposal model and a full BF16 target. Direct decoding measures the target alone. Rates exclude setup and prompt processing. All three Qwen sizes matched every single-token reference logit on 416 held-out positions per model. TinyLlama matched on 532.
<!-- end measurements -->

[Method, options and reproducibility](BF16.md) · [Raw BF16 results](results/bf16/) · [Earlier INT8 and Q4 benchmarks](RESULTS.md) · [Published Qwen GPU figures](https://qwen.readthedocs.io/en/v2.5/benchmark/speed_benchmark.html)

## Run Qwen2.5

Use a Linux x86-64 CPU with AVX-512 BF16, BW, DQ and VL. Speculative decoding also uses VNNI. The commands below use GCC and G++ 14, Make, curl, tar and Python 3.11 or newer. Allow about 8.2 GB for the two checkpoints and their converted copies. The pinned llama.cpp archive supplies the Python GGUF writer. Building llama.cpp itself is optional.

```bash
make -j4 qwen check-bf
python3 -m venv .venv
source .venv/bin/activate
scripts/fetch_reference.sh
python -m pip install .deps/llama.cpp-v1.1.1/gguf-py tokenizers==0.21.4
python scripts/fetch_qwen.py q05 q15
python scripts/chat.py --model q15 --steps 96 'Why does a glass of ice water collect droplets?'
```

For 3B, run `python scripts/fetch_qwen.py q30` and select `--model q30`. The demo uses q05 to suggest tokens for every Qwen size. Pass `--serial` to the Python demo to disable that draft. The engine chooses a thread count from the available CPUs, OpenMP settings and the cgroup v2 quota. Override it with `--threads N`.

## Earlier C runner

The C runner handles quantization, tokenization, RoPE, grouped-query attention, the KV cache, SwiGLU and greedy decoding. Its weight formats and numerical behavior differ from the BF16 runner.

## Run a story model

Linux x86-64, GCC 12 or newer with OpenMP, GNU assembler, Make, curl and sha256sum are needed. I tested GCC 14.2. The download script checks SHA-256 hashes and reuses existing files. Run commands from the project directory.

```bash
make
make check
scripts/fetch.sh
make integration
build/llm models/stories15M.bin models/tokenizer.bin auto 'Once upon a time' 64 1
```

The default build uses native CPU features. Rebuild on each target machine. For a binary that can move across x86-64 CPUs, use `make clean && make ARCH=-march=x86-64`. The CPU feature check still selects assembly when available. Auto selects AVX-512 VNNI, then AVX2, then the portable C INT8 backend. Q4 needs AVX-512 VNNI. FP32 may be faster than the portable fallback.

## Run TinyLlama 1.1B Chat

Conversion requires Python 3 and NumPy. Allow about 9 GB of disk for the download, conversion and both packed copies. The initial download is about 2.2 GB. The converter is specific to this BF16 checkpoint. It interleaves the real and imaginary RoPE coordinates in Q and K and writes the separate classifier. The existing tokenizer uses the same 32,000 IDs and scores, with extra newlines around the BOS and EOS strings.

```bash
scripts/fetch.sh tinyllama
build/llm pack8 models/tinyllama.bin models/tinyllama.q8 4
build/llm pack4 models/tinyllama.bin models/tinyllama.q4 4
```

Packing is optional and refuses to overwrite an existing output. Use Bash for the multiline prompt.

```bash
prompt=$'<|user|>\nWhat is the capital of France?\n<|assistant|>\n'
build/llm models/tinyllama.q8 models/tokenizer.bin auto "$prompt" 48 4
build/llm models/tinyllama.q4 models/tokenizer.bin auto "$prompt" 48 4
```

Choose INT8 for closer agreement with FP32. Q4 reduces traffic and can change the response substantially. Both packed formats keep the input embedding table and normalization weights in FP32. The runner maps packed files read-only. Mapping time excludes page faults on later accesses. Original FP32 files are needed for benchmarks against FP32.

## Interface

```text
build/llm MODEL TOKENIZER [MODE] [PROMPT] [STEPS] [THREADS] [TRIALS]
build/llm pack8|pack4 INPUT_FP32 NEW_FILE THREADS
```

- `auto` uses INT8 for an FP32 checkpoint or the stored precision for a packed file.
- `vnni`, `avx2`, `portable`, `q4` and `fp32` force a backend.
- `bench` and `bench4` compare INT8 or Q4 with FP32. Steps count all positions, including the prompt. Each timed step evaluates all vocabulary logits for one token.
- `prefill` on a packed model compares serial and grouped processing of the supplied prompt. It verifies all K and V entries byte for byte. Steps are ignored in this mode, subject to the context-length check.
- Generation defaults to 64 new tokens, one thread and greedy selection. It stops on BOS, EOS or the context limit. Benchmarks default to five trials. Text goes to stdout, setup and generation timing to stderr.

Use trusted, finite weights in the legacy little-endian llama2.c FP32 format with a matching tokenizer, or the project's CPULLM02 packed format. The runner assumes RoPE base 10000 and RMS epsilon 1e-5. It does not read arbitrary GGUF, Hugging Face or newer llama2.c files directly. It supports dense Llama layers, with no bias, sliding window, mixture of experts or extended RoPE scaling. Chat templates are supplied by the caller.

## How the kernel works

[Assembly](src/dot.S) uses the System V x86-64 ABI and Intel syntax. [The C API](src/kernel.h) exposes packing and projections. A matrix has one output per row. Columns are limited to 65,536 for bounded INT32 accumulation. Use normal FP rounding to nearest, finite neural-network values and Q4 scales representable in FP16. Each caller needs separate scratch and output arrays. The packed weights can be shared.

- **INT8** uses one scale per weight row and one per input vector. The assembly broadcasts four unsigned activation bytes and multiplies them by signed weight bytes with `vpdpbusd`. Starting each accumulator at `-128 * sum(weight_codes)` cancels the input offset. Eight accumulation chains produce 64 outputs without horizontal sums.
- **Q4** fits a scale for each 32 weights, stores it in FP16 and packs two nibbles per byte. A 64-row block occupies 1,152 bytes, or 4.5 bits per weight including scales. Activations are signed INT8. Subtracting eight times the group activation sum corrects the unsigned nibble offset. Group results accumulate in FP32.
- **Prompt processing** reuses each INT8 weight load across four input vectors. Q4 shares unpacked weights between pairs within a four-token block. The causal attention loop processes positions in order. It skips the vocabulary projection for earlier prompt positions.
- **Decode** evaluates one new token at a time. OpenMP divides sufficiently large projections by output tile. Small matrices and extra threads can increase overhead. Benchmark the actual CPU and model.

## Tests and measurements

```bash
make check
make integration
make micro
make sanitize
make integration
make clean && make
scripts/fetch.sh all
scripts/measure.sh
```

The sanitizer target rebuilds with AddressSanitizer and UBSan. On hosts that trace child processes, LeakSanitizer can fail to initialize. In that case use `ASAN_OPTIONS=detect_leaks=0` for the sanitizer and integration commands. Return to the optimized build before measuring. Assembly is checked against independent row-major calculations, with output canaries, tails, signed extremes and comparisons between single and grouped projections.

## Sources

- [Qwen2.5 Instruct 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) and [3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) use their respective model licenses. The 3B release has separate Qwen terms. The [fetcher](scripts/fetch_qwen.py) pins source revisions and SHA-256 digests.
- [llama.cpp v1.1.1](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1) is the optional CPU reference. The implementation of the vector exponential adapts ggml code under its [MIT license](LICENSE.ggml). The repository's [Apache 2.0 license](LICENSE) and third-party licenses are included.

- [Andrej Karpathy's llama2.c](https://github.com/karpathy/llama2.c) supplied the adapted transformer and tokenizer in src/llm.c. See [MIT notice](LICENSE.llama2.c). The reference run.c used here had SHA-256 `9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd`.
- [TinyStories checkpoints](https://huggingface.co/karpathy/tinyllamas) and [TinyLlama 1.1B Chat v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) are third-party weights subject to their respective terms. The source archive excludes weights and tokenizer data.
