# GPT-OSS 20B on a three-worker CPU

The [ggml-org GPT-OSS 20B GGUF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/tree/41e8a94d15d62070b36cf4553a0250717ecf46b8) is 11.28 GiB. The experts use MXFP4 and the attention and output matrices use Q8_0. There are 32 experts per layer and the model selects four. The kernels keep every selected expert and the original four-bit weights.

## Original GGUF layout

With `--weights mapped` the runtime reads the tensors directly from the file. The [raw timing samples and score hashes](avx512/gpt-oss-20b-mapped.json) cover four rotations on Linux with three workers pinned to logical CPUs 0, 2 and 4 on an AMD EPYC 9V74 VM. The VM exposes five logical CPUs, a four-CPU quota and 16 GiB of memory. The host supports AVX-512 VNNI and lacks AVX-VNNI. All builds use [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/tree/88405c1afe4557e6e90e078650d94d61a3a568aa).

| CPU implementation | Prompt tokens/s | Generated tokens/s |
|---|---:|---:|
| Stock AVX2 in the same build | 16.52 | 7.90 |
| 256-bit VNNI, original MXFP4 kernels | 18.15 | 8.03 |
| **512-bit VNNI, MXFP4 and Q8_0** | **38.55** | **10.48** |
| Upstream native build, timing only | 16.01 | 7.27 |

Each invocation warmed up both workloads and measured two repetitions of a 128-token prompt and a separate 32-token generation. Rates are medians of the per-round median rates. Comparing within each round, the median speedups over the stock AVX2 control were **2.33× for prompts and 1.34× for generation**. Against native llama.cpp they were **2.31× and 1.39×**. AVX-512 won all four prompt rounds and three of four generation rounds against native. In the other generation round native reached 10.11 tokens/s and AVX-512 reached 10.03. Timings vary on this shared machine.

Before timing, stock, 256-bit and 512-bit modes processed the same nine input chunks at 456 positions. The input IDs, top choices and all **91,696,128 FP32 scores matched bit for bit**. The pinned model SHA-256 is `27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901`. The score SHA-256 is `64d064938733a3c8452177aaab26fbe30e44c47bd6330bb1d6ccef204fcc56c9`.

The timing workload uses synthetic token IDs, excludes startup, and runs entirely on CPU. Native llama.cpp was compiled separately with `GGML_NATIVE=ON`. Its numerical output is outside the parity comparison. This run provides no GPU measurement.

## How the kernels work

The [row-major kernel](../../src/desktop/mxrows_512.inc) reads pairs of 17-byte blocks. It decodes E2M1 codes with a lookup table and applies E8M0 exponents. It shares the weight decode across as many as eight routed inputs and preserves the x86 accumulation order for each output. The panel uses the worker's existing 144 KiB scratch space. Odd block counts, short strips and exceptional signed inputs can fall back to ggml.

The [packed kernel](../../src/desktop/mxfp4_512.inc) works on the separate 8×8 layout. It visits eight output rows at a time and accepts one to four independently routed inputs. The two layouts use different reductions in the original library. Always check each layout against its own stock reference.

## Reproduce

Follow the [Linux build instructions](../../DESKTOP.md#linux-x86-64) and use a mask that selects one logical CPU per worker on your machine. Set the binary directory to the one you built. To include native llama.cpp, build the pinned source in a separate directory.

```sh
python3 scripts/fetch_desktop.py gpt-oss-20b
cmake -S .deps/llama.cpp -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build build/native --target llama-bench --parallel 4
taskset -c 0,2,4 python3 scripts/bench_avx512.py gpt-oss-20b --no-repack \
  --bin-dir build/linux/bin --native-dir build/native/bin --threads 3 --mask 0x15 \
  --prompt 128 --generate 32 --repeats 2 --out local-runs/oss-mapped.json
```
