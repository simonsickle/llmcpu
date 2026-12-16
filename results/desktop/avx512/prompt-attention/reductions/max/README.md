# Exact 64-column maxima in prompt attention

Each [b13171 attention tile](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cpu/ops.cpp#L9431-L9462) finds the largest score in each row after scaling and mask addition. The [default maximum](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cpu/vec.h#L1733-L1741) compares 64 floats in order. Each comparison depends on its predecessor. Rows are independent, and the prompt code already stores all scores contiguously.

The Linux x86-64 experiment keeps the same eligibility checks as the tiled products. `LLMCPU_FA512=1 LLMCPU_FA512_MAX=1` enables maximum reduction independently of the key transpose and mask shortcuts. The existing AVX-512 VNNI check includes AVX-512F, DQ, BW and VL and checks OS support for the extended registers. Only the local GCC or Clang implementation contains the new instructions. The external Windows functions and the restricted build retain the original maximum.

## Reduction

1. Load four vectors of 16 scores per valid query row. Use `VFPCLASSPS` to identify either signed zero, either kind of NaN or a subnormal. Any of these causes the entire row to use the original loop. Subnormals treated as zeros by DAZ still trigger this check.
2. For other rows, use the FP32 bit patterns as signed integer keys. Keep positive numbers unchanged. Flip the 31 magnitude bits for negative numbers. Larger negative magnitudes now sort lower. Negative infinity sorts below every finite value and positive infinity sorts above them.
3. Reduce with integer maxima and reverse the transform on the winning key. Set the corresponding bit of a 64-bit validity mask. The original query loop reads only completed entries. It calls the usual maximum on all remaining rows.

In the accepted set every equality has identical bits. The [original MAX expression](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-impl.h#L39-L40) chooses its second operand on equality or an unordered comparison. That choice matters for signed zero and NaN. Handling these cases in the original order also preserves its floating-point exception behavior. The integer reduction and classification leave MXCSR alone. Scaling, mask addition, rescaling, exponential evaluation and the FP32 and FP64 sums keep their original instructions and accumulation order.

With `LLMCPU_TRACE=1`, the first tile with at least one completed row writes `llmcpu tiled attention max AVX-512`. A fully hidden tile can be skipped before any product. An entirely exceptional tile can perform both products without using a precomputed maximum.

## Direct and graph checks

[Direct comparison](maximum.cpp) · [Probe build](maximum.sh) · [Graph runner](graph.py)

The standalone comparison calls the actual `ggml_vec_max_f32` implementation. It checks the row bitmap, untouched exceptional slots, output bits and floating-point status. Its corpus varies all 64 lane positions, both signs, every exponent and four significands with four rounding modes and all four DAZ/FTZ combinations. Additional read-only score buffers end or start at protected pages. The guarded tests mix ordinary and exceptional rows, including a signed-zero tie, opposite infinities, a NaN between finite values and a final signaling NaN.

The graph runner pins the earlier mask probe, repeats its 63 graph configurations with maximum reduction requested, then checks the absent, disabled and invalid settings on fully visible tiles. Each comparison checks the complete input buffer, all FP32 output bytes and actual dispatch markers against the original build. Every record must also match the row-bound experiment's corresponding input and output hashes.

To run on an AVX-512 VNNI Linux machine, use the repository root and set `d` to this directory. Set `old` to the full control source export, `s` to the candidate export after linking the two generated attention operators and `work` to a fresh temporary directory on an executable filesystem. The direct probe builds the candidate code from source and takes the CPU support libraries from the normal control.

```bash
set -euo pipefail
bash "$d/maximum.sh" "$s" "$old/build/linux" "$work/direct"
python3 -BS "$d/graph.py" run "$s/build/linux" "$old/build/linux" "$work/wide" wide --pack
python3 -BS "$d/graph.py" run "$s/build/desktop-avx2" "$old/build/desktop-avx2" "$work/restricted" restricted --pack
python3 -BS "$d/graph.py" audit --files "$work/wide/proof.json" "$work/restricted/proof.json"
```
