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

## Repacked layout

With repacking enabled, a [separate five-way rotation](avx512/gpt-oss-20b-repacked.json) used the same host, affinity, model, token counts and two repetitions per workload. The loader reported 9,682 MiB for CPU_REPACK. Each invocation started a fresh process. Timed rates exclude model loading and repacking.

| CPU implementation | Prompt tokens/s | Generated tokens/s |
|---|---:|---:|
| [Original llmcpu](https://github.com/simonsickle/llmcpu/commit/a035e452d2e49f0b1f3264e8d0f93f7ba8eeac19f2e5dff47adc2d03046ffc48) | 18.41 | 7.65 |
| Stock AVX2 in the same build | 19.99 | 8.20 |
| 256-bit VNNI, original MXFP4 kernels | 20.54 | 8.41 |
| **512-bit VNNI, MXFP4 and Q8_0** | **37.17** | **10.14** |
| Upstream native build, timing only | 19.91 | 8.57 |

The median paired speedups over the original llmcpu build were **1.99× for prompt processing and 1.23× for generation**. Against native llama.cpp they were **1.87× and 1.12×**. AVX-512 won all five rounds against both controls on both workloads. The CPU traces confirm that both the packed single-vector kernel and the shared routed kernel ran.

All four llmcpu configurations matched on the same 456 input IDs, top choices and **91,696,128 FP32 scores**. The score SHA-256 is `00b627c3f56a9e1c47d388898d0024b8fad8f1a4f7979426a0149fa08b9e60ea`. The two timing experiments ran at different times on a shared machine.

## Independent layout check

**Keep the weight layout fixed for reproducible results.** A separate build linked the checker to unmodified llama.cpp b13171 with the same AVX2 build options. This avoids all llmcpu backend hooks. The [two-layout check](avx512/gpt-oss-20b-layouts.json) matched the stock control on every score within each layout, 183,392,256 FP32 values in total. The identical score hashes above connect those checks to the timed implementations. The independent reference build differs from the native timing build, which enables host-specific compiler optimizations.

Comparing the two upstream layouts on the same 456 input tokens, all 456 score rows differed and **61 top tokens changed**. At zero-based position 58, for example, the mapped layout selects token 558 and the packed layout selects token 11. Each step uses a fixed input token so later inputs are unaffected by earlier predictions. This measures a numerical difference between two upstream computation paths. It does not assess which output is better.

## How the kernels work

The [row-major kernel](../../src/desktop/mxrows_512.inc) reads pairs of 17-byte blocks. It decodes E2M1 codes with a lookup table and applies E8M0 exponents. It shares the weight decode across as many as eight routed inputs and preserves the x86 accumulation order for each output. The panel uses the worker's existing 144 KiB scratch space. Odd block counts, short strips and exceptional signed inputs can fall back to ggml.

The [packed kernel](../../src/desktop/mxfp4_512.inc) works on the separate 8×8 layout. It visits eight output rows at a time and accepts one to four independently routed inputs. The two layouts use different reductions in the original library. Always check each layout against its own stock reference.

## Packing the weights on load

The [AVX2 packer](../../src/desktop/dispatch.cpp) writes eight exponents together and interleaves four pairs of adjacent rows. It uses exact 16-byte payload reads for the 17-byte blocks. The original ggml packer supplied the byte-level reference. The generated layout is compatible with existing prepared files.

In the [single-worker comparison](avx512/mxfp4-pack.txt), we alternated the implementation order over six trials per matrix. At width 2,880 the selected implementation (`avx2_p`) reached 40.95 GB/s on 286 KiB and 7.69 GB/s on 16,351 KiB, compared with 21.12 and 6.26 GB/s for stock. The AVX-512 insert variant (`zmm`) reached 29.69 and 7.09 GB/s. The gather variant (`zmm_g`) trailed both. Rates count original matrix bytes divided by elapsed time.

The [loader callback trials](avx512/mxfp4-grain.txt) compared adding workers every 4 or 8 MiB. At 4,303 KiB, starting another thread increased the time in both 4 MiB trials. The loader now uses 8 MiB for MXFP4, keeps small tensors on the calling thread and caps the worker count at the Linux affinity mask size. These are in-memory packing tests. Total startup also depends on reading the model and allocating the destination.

Run `check-kquants` to check the installed packers against stock for unaligned and multi-expert tensors. `check-kquants --bench` includes an in-memory MXFP4 timing at width 2,880. Set `LLMCPU_NO_MX_PACK=1` to force the original loader routine without changing matrix computation.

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

To measure the repacked layout, omit `--no-repack` and choose a new output file. For the original llmcpu baseline, build the linked commit in a separate checkout with the same dependency revision. Pass its binary directory as `--base-dir` on the repacked run.

To check against the unmodified backend too, build the independent checker and add `--reference-dir build/upstream/bin` to either benchmark command. The benchmark stops before timing if any input ID, top token or score differs.

```sh
cmake -S src/desktop -B build/upstream -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLMCPU_REFERENCE_ONLY=ON
cmake --build build/upstream --target check-desktop-logits --parallel 3
```
