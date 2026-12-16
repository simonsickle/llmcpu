# Transposing 64 FP16 keys with AVX-512

The [b13171 prompt loop](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cpu/ops.cpp#L9393-L9411) converts each key to FP32 and stores it along a column of a 128 by 64 scratch panel. The [x86 mapping](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cpu/simd-mappings.h#L148-L179) looks up individual values in a table initialized by ggml.

This variant replaces that step with 32 transposes of 16 by 16 values. It loads each 32-byte input segment unaligned and widens 16 half values at once, with exceptions suppressed. Local shuffles transpose four rows inside each 128-bit lane. Two lane exchanges combine four groups of rows. Each store writes 16 consecutive keys at a single coordinate in the unchanged panel. The last load ends at byte 256 of row 63. No extra panel or retained model state is needed.

Request both `LLMCPU_FA512=1` and `LLMCPU_FA512_PACK=1`. The first flag selects the existing candidate's two packed matrix products on eligible prompts. The second adds only the key transpose. Its marker `llmcpu tiled attention K pack AVX-512` appears once with `LLMCPU_TRACE`, after a completed transpose and before the first matrix product. Full-tile masking still runs first. A completely hidden tile loads no keys.

## Native results

[Build records](build.json) · [Combined patch](release.patch.gz) · [Comparisons and transcripts](native.json.gz) · [Matrix products alone](../README.md)

On the AVX-512 host the [direct probe](pack.cpp) matched all 65,536 half encodings at each of 256, 274, 2,048 and 2,058 byte strides. Each set checked unchanged source bytes, output guards and the MXCSR control and status register. Together these cover 262,144 conversions.

The [graph probe](../probe.cpp) compared with the same clean b13171 parent as the products-only trial. Eleven regular-build graphs used the wider products. Eight also used the transpose. The three remaining active graphs exercise the independent packing switch. The [records](native.json.gz) contain the complete input and output digests and dispatch traces.

| Linux build | Graph pairs | Matching FP32 outputs | Wide products | Key transpose |
| --- | ---: | ---: | ---: | ---: |
| Regular | 40 | 6,182,912 | 11 | 8 |
| Restricted | 40 | 6,182,912 | 0 | 0 |

From the repository root verify the saved data without weights or a server.

~~~bash
d=results/desktop/avx512/prompt-attention/pack
python3 -BS "$d/verify.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

Follow the [rebuild instructions](../README.md#repeat-on-an-avx-512-vnni-linux-cpu) with `variant=pack`. The combined patch already includes the two matrix products. Apply it once to the clean parent.
