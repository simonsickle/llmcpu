# AVX-512 softmax with the original AVX2 sums

[Source change](release.patch.gz) · [Build identities](build.json) · [Original reports](native.json.gz) · [Native probe](probe.cpp) · [Graph comparison](graph.py)

This candidate accelerates the 64-column softmax step of [tiled prompt attention](../../README.md) on Linux x86-64. Enable `LLMCPU_FA512=1 LLMCPU_FA512_SOFTMAX=1`. The original CPU, reference, shape, layout and FP32 checks still apply. Key packing and uniform mask handling are independent options. The Windows external caller and AVX2-only build keep the original softmax. With `LLMCPU_TRACE=1` the first accelerated row prints `llmcpu tiled attention softmax AVX-512`.

## Arithmetic

The [b13171 AVX2 exponential](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cpu/vec.h#L1280-L1317) ends its common path with a fused multiply-add. The upstream AVX-512 version uses a different rounding point. The candidate evaluates the AVX2 polynomial on 16 lanes at a time with the same sequence of operations per lane. Its source includes the upstream license.

The function first subtracts the running maximum from all 64 FP32 scores. If any result is nonfinite or its magnitude exceeds 86, the original AVX2 function takes the complete, unchanged row. This includes partial masks with negative infinities. At the limit, `86 × log2(e)` is about 124.07. Even rounding away from zero gives at most 125, within the common branch of the original polynomial.

The [original denominator](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cpu/vec.cpp#L717-L738) sums groups of eight. Each group adds its high four values to its low four, then adds high and low pairs, then the two remaining terms. All these additions stay in FP32. A permutation puts the eight partial sums back in their original order before the sequential FP64 accumulation. The caller still performs the original update of the running sum.

## A failure that changed the code

The first probe found a one-lane difference when GCC specialized the function for a known maximum of positive zero. The specialized code removed the four vector subtractions. With downward rounding and flush-to-zero enabled, denormals-as-zero disabled (`MXCSR=0xbf80`), the input `-0x1p-149` produced `0x1.fff77ep-1` instead of `1.0`. The reference subtraction had flushed the subnormal to negative zero. This changed the denominator and the underflow flag as well.

An empty inline assembly expression now keeps the maximum in a register and hides its constant value from the optimizer. This preserves the subtractions without emitting a separate arithmetic instruction. The same probe then matched all 73,499,648 FP32 outputs, 1,148,432 FP64 sums and the corresponding MXCSR values. It covers four rounding modes, all four combinations of the two denormal settings, 16 pointer offsets, every half encoding, explicit exceptional inputs and triangular masks. These tests compare the actual linked AVX2 function with the corrected candidate.

## Verify

From the checkout root, verify the saved results with Python 3.11 or newer and GNU patch.

```bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/reductions/softmax
python3 -BS "$d/../verify.py" softmax
(cd "$d" && sha256sum -c SHA256SUMS)
```

To run the [direct comparison](softmax.sh) again, follow the [rebuild instructions](../README.md). Use the candidate source export as `src`, the complete Linux control build as `build`, and an unused output path on an executable filesystem.

```bash
bash "$d/softmax.sh" "$src" "$build" "$work/direct"
```

The [graph driver](graph.py) also compares the physical inputs and complete outputs to the [row-bound records](../../mask/rows/README.md). Of 25 original graphs eligible for wider products, four have at least one hidden value in every 64-column row. Those four use the original softmax throughout. Three further graphs test an absent switch, a disabled switch and an invalid spelling. These checks concern arithmetic and dispatch. Time to read or answer a document depends on the whole model.
