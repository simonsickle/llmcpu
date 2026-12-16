# Skip padded query rows in AVX-512 prompt attention

Use the CMake file in `src/desktop` with the same `fa512.inc` as the mask experiment. No additional switch is required. `LLMCPU_FA512=1` requests the wide products. The key transpose and uniform mask shortcuts retain their own switches.

## Why the result should match

In b13171 the tile width is 64. The last query tile of a head or work chunk may contain fewer valid rows. Both wide matrix products already stop at that boundary. Query rows have independent maxima, denominators and value accumulators. The new bound skips scaling, maximum and softmax work and masked-row clearing past the last valid row. Every valid row retains its original operations and reduction order. The output copy already stops at the same row. The fallback keeps the full 64-row loops.

For example, on a non-NUMA layout with three workers, 256 positions and 16 heads give 4,096 rows in 12 work chunks of up to 342 rows. Eleven cuts split tiles inside heads. A fully visible key block then requires 4,096 rows of softmax work instead of 4,800. A completely masked tile still skips the products.

The two 32 KiB scratch panels for keys and values also avoid their initial zero fills on the wide path. The shared eligibility check requires direct addressing, equal key and value lengths, 128 coordinates and an exact multiple of 64 keys. Each non-skipped tile overwrites every key panel element before the first product and every value panel element before the second. A skipped tile reads neither panel. The initial query padding, score clear and value accumulator clear are unchanged. Ragged or indexed keys retain the original pre-clears. If eligibility later permits short key tiles, revisit both clears.

## Native evidence

[Build hashes](build.json) · [Combined source patch](release.patch.gz) · [Graph and mask records](native.json.gz) · [Earlier mask variant](../README.md)

Only the CMake substitutions changed from the mask variant. Both builds matched all 10,971,136 FP32 output values in 63 pairs of CPU graphs. The regular build reported 25 graphs using the wider products, 21 using key transposition and nine taking a uniform mask shortcut. The restricted build reported none of these paths. The cases include a diagonal mask with packing disabled. The separate mask test covered all 8,388,608 lane, background and bit-pattern combinations, 34,304 guarded tiles and 1,064,960 FP32 additions. The physical inputs and all FP32 outputs also matched the earlier mask trial.

Use Python 3.11 or newer and GNU patch from the project root.

~~~bash
d=results/desktop/avx512/prompt-attention/mask
python3 -BS "$d/verify.py" --rows
(cd "$d/rows" && sha256sum -c SHA256SUMS)
~~~

For a fresh comparison follow the [rebuild instructions](../README.md#verify-or-repeat) with `rows=1`. The patch includes the matrix products, key transpose and mask operations. The graph test checks implementation equivalence. The reduction in arithmetic alone does not establish an end-to-end speedup.
