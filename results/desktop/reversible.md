# Exact matrix layouts on the i9-13900K

The reference is the local GGUF, including its published quantization. A smaller representation is possible when the observed weights use only part of the original code space. For unrestricted values a reversible fixed-length map from 32 bits to 16 would have to assign at least two inputs the same code. The loader therefore checks each proposed reduction and leaves unsupported matrices on their original path.

Two distinct checks matter. The decoder must recover every weight, and the arithmetic must combine products in the same order as the reference. Even a reversible repack can change FP32 results if it reassociates sums.

[Matrix methods and guarantees](matrix-methods.md) covers score bounds, vector corrections, grouped attention, fused recurrence, row selection and which operations can change a result.

## How much room is left in the codes

[MINE](https://arxiv.org/abs/2611.09424) studies entropy decoding in the inference kernel. [ZipServ](https://arxiv.org/abs/2603.17435) uses fixed layouts to keep decompression parallel. Both motivate measuring the actual symbol distribution before paying the cost of a decoder.

In [samples from the local files](entropy-codes.md), independent coding of Qwen4 expert weights leaves about 3.1% of total block bytes available for compression at the ideal entropy rate. An optimal binary prefix code would save about 2.3% before overhead. Inkling’s eight-bit expert samples have more room at 17.2%. The local tables below exploit a stronger property. Each small block uses its own subset of values. This can save more than one distribution over a whole projection type. The estimates are for bytes, and actual timing must include table reads and decompression.

## Removing zero bits

For each candidate FP32 matrix, interpret the binary words as unsigned integers `b`. Compute a bitwise OR of all the words. When the low half of the OR is zero, the identity

```text
((b >> 16) << 16) == b
```

holds for every weight, including signed zero. The [packer and inner loop](../../src/desktop/kquants.S) use `vpsrld` and `vpackusdw`, then `vpunpcklwd` and `vpunpckhwd` with a zero register to reconstruct FP32. The order produced by the lane-local pack is exactly the order the unpacks need. The activation, four FMA accumulators and reduction stay in FP32.

| Model | Wide matrices accepted | Original bytes | Bytes read from the packed copy |
|---|---:|---:|---:|
| Qwen4 | 40/40 | 83,886,080 | 41,943,040 |
| Inkling 2 Mini | 72/72 | 84,934,656 | 42,467,328 |

The [runtime](../../src/desktop/upper.cpp) holds the packed copy in memory for the lifetime of the model. It keeps the originals available for prompt processing. It excludes 64-input Inkling projections because their short inner loops made unpacking more expensive than the saved reads on this CPU. A single nonzero discarded bit rejects the entire matrix.

## Representing 8-bit expert weights with 4-bit indices

Some Inkling Q8_0 blocks have a small local alphabet. A 16-value half of a block can contain zero and up to seven distinct nonzero magnitudes, with both signs. This requires at most 15 codes. Two halves can use entirely different alphabets. The [offline encoder](../../src/desktop/pack_palette.cpp) lets smaller alphabets share a table with a superset. Each entry is a byte from the integer domain, without fitting or rounding.

| One block of 32 weights | Original | Lookup layout |
|---|---:|---:|
| Coefficients or selectors | 32 bytes | 16 bytes |
| Original binary16 scale | 2 bytes | 2 bytes |
| Table offset | 0 bytes | 2 bytes |
| Total before shared tables | 34 bytes | 20 bytes |

One AVX2 `vpshufb` looks up both halves with separate 16-byte tables. The table contains `u = w + 128`. AVX-VNNI expects unsigned weights and signed activations. For each group of four integer products the following identity puts the result back into the signed domain.

```text
sum(w_i * x_i) = sum(u_i * x_i) - 128 * sum(x_i)
```

Compute the correction once for each activation group, then reuse it for all output rows. The packed kernel applies the original scales and the original FP32 reduction tree. It uses the original path for the exceptional activation byte −128 because the reference uses wrapping byte negation. Expert selection and the number of active experts are unchanged.

Ten matrices were eligible in layers 0, 1, 2, 3, 4, 5, 8, 11, 14 and 17. Layers 20 and 23 stayed in Q8_0. The table counts ranged from 2,538 to 2,957 pairs per matrix. Each file reserves 8,192 pairs plus a guard pair and a 64-byte header. Across the ten accepted matrices the original **3,609,722,880 bytes** became **2,125,988,800 bytes**, down **41.10%**. Offline preparation including byte verification took 59.82 seconds on this machine. The original GGUF remains on disk. Single-token inference reads the lookup files only for the selected experts.

## Extending the same arithmetic to five-bit codes

The Q5_0 decoder joins each low nibble with its bit from the high plane, then subtracts 16. The signed range includes −16 but excludes +16. In a symmetric table, a slot for −16 and one for zero leave space for seven positive and negative pairs. Some halves need more than seven magnitudes. We represent their observed signed sets directly and merge sets only if the union fits in 16 slots. This keeps the same inner loop for Q5_0 and Q8_0. The independent checker reconstructs both the original high plane and the low nibbles. A Q5_0 source block occupies 22 bytes, so replacing it by a 20-byte record offers a smaller bandwidth saving than for Q8_0.

Ten of the twelve Inkling Q5_0 matrices fit, in layers 6, 7, 9, 10, 12, 13, 15, 16, 18 and 19. They needed 197–264 table pairs apiece. Layers 21 and 22 use the original weights. The accepted matrices went from **2,335,703,040 to 2,125,988,800 bytes**, a reduction of **8.98%** with the table directories included. Preparation with verification took 39.99 seconds.

## One index for both the scale and the lookup tables

Most Inkling experts reuse the same scale and the same two 16-entry tables across many blocks. Layer 17 alone had 74,645 distinct combinations, which exceeds a 16-bit index. The [encoder](../../scripts/prepare_palette.py) starts a new dictionary at each expert. Each entry identifies the two byte tables and the original FP16 scale widened to FP32. This gives the kernel aligned code loads and removes a half-to-float conversion from the inner loop.

The encoder sorts entries by frequency. The 16 nibble-pair bytes stay intact. Two more bytes select the entry. In assembly, multiplying this offset by four addresses the 32-byte lookup table and shifting it right by three selects the scale. An expert can have up to 8,192 entries. A larger dictionary makes the encoder fall back to the original matrix. The file also reserves guard space for both arrays. The independent decoder checks every scale, including its sign, and reconstructs both halves of every source block.

| Inkling down projections | Original | With separate scales | With joint index | Saved from original |
|---|---:|---:|---:|---:|
| Ten Q8_0 matrices | 3,609,722,880 | 2,125,988,800 | 1,948,086,504 | 46.03% |
| Ten Q5_0 matrices | 2,335,703,040 | 2,125,988,800 | 1,949,569,704 | 16.53% |

Byte counts include headers, directories, shared tables and guards. These figures apply only to the twenty accepted projections. The other four projections keep their GGUF representation. The files are optional additions to disk usage. Preparation from existing tables with a full GGUF comparison took 59.41 seconds for Q8_0 and 66.43 seconds for Q5_0 while another CPU verification was running.

### Reusing one dictionary across an expert batch

Inkling can route several tokens to the same expert in one call. The joint format lets one table lookup supply the original scale and all 32 signed coefficients for several independent products. One shared coefficient vector feeds two, three, four or eight activation vectors. A group of five through seven uses the eight-vector kernel with repeated input pointers and stores only the requested outputs. For nine through 32, the worker expands eight adjacent rows once into a local panel. Its eight partial sums retain the original accumulation order, even when the input positions and output slots are scattered.

The [batch checks](lossless-routed.md) matched all 115,233,408 paired scores. In the [timing trials](layouts-routed.md), using the Q8_0 dictionary for both prompt processing and generation beat the ordinary CPU path in 40 of 48 paired requests. Adding Q5_0 won 44 of 48. On this machine `--exact-pack` enables the Q8_0 version. The second dictionary needs another 1.82 GiB. Select `--lossless-floats --palette-experts joint` to use both after preparing both. Set `LLMCPU_JOINT_BATCH=0` to confine joint lookups to single-token generation.

## Compressing BF16 without rounding

Split a 16-bit word into a low byte and a high byte. The low byte stays intact. Each 16-position shuffle lane looks up the high bytes of two consecutive groups from the same 16-entry table. A lane can encode both groups exactly when their combined high-byte alphabet fits. The encoder starts with the most frequent high bytes in the matrix, replaces unused entries with rare values and deduplicates equal pairs of tables across matrices. A matrix that cannot be represented stays in the GGUF.

Each 64-weight record contains 64 low bytes, 32 index bytes and a 2-byte table offset. That works out to **12.25 bits per weight** before the shared directory and headers. The permutation used by the [encoder](../../scripts/prepare_dense.py) puts the low bytes in the order needed by AVX2 unpacks. The kernel restores each BF16 word inside a register and appends the zero bits it would normally acquire when widened to FP32. It interleaves two output rows with independent accumulators. No dense temporary matrix is required. [NyoomFloat12](https://openreview.net/pdf/68d4cab97f1e2d72f6fd81548fbef469e3f1a35d.pdf) also explores high-byte compression. This CPU version uses paired shuffle tables and an original-matrix fallback.

The Qwen4 encoder produced 4,186 table pairs for 130 eligible matrices. Their **372,244,480 bytes** became **285,278,560 bytes**, down **23.36%**. One matrix was ineligible. Preparation with verification took 9.32 seconds. This is a smaller representation of those matrices. The local GGUF remains on the SSD alongside the new file.

## Rearranging eight-bit dense rows

A separate layout retains the eight-bit values and all original scales. Each 8 × 64 tile has 512 coefficient bytes and 16 half scales. The coefficients are in four-byte groups across eight rows. A single broadcast of four activation bytes supplies eight different output rows to `vpdpbusd`. The kernel keeps the eight partial sums of the original dot in eight registers for each group of rows. It combines them in the original floating-point order. This changes the access pattern at **zero reduction in weight size**. The sidecar file includes a small header for every matrix.

On Qwen4, preparing 263 matrices took 18.26 seconds including verification. Their 2,144,665,600 bytes became 2,144,699,328 bytes including headers. Forty matrices with 260 rows did not fit a whole number of tiles.

### Pairing adjacent rows offline

A second Q8_0 tile format interleaves two neighboring rows so a single broadcast of eight activation bytes and the corresponding bias terms can feed two dots. Keep every high bit of the stripe and row index. For the low bits `(s, r)` of the original four-byte stripe and row, write to `(s XOR r, s)`. To recover the original from a stored pair `(a, b)`, use `(b, a XOR b)`. This three-cycle also explains why applying the encoder twice is insufficient to restore the source.

Each group of eight neurons and 64 coefficients still uses 544 bytes including the 16 original half scales. For the second dot, the kernel exchanges neighboring scales and carries these partial sums in the same exchanged order until the final reduction. Neither operand of a floating-point operation changes. The full-file checker reconstructs every original byte. The arithmetic checker builds the packed weights separately and evaluates the same inputs with the stock GGUF dot product. Both tests matter because a reversible layout can still be interpreted incorrectly by the kernel.

## Folding six-bit scales before the dot product

For dense Q6_K prompts a scale is shared by 16 consecutive codes. A single activation block has 256 signed bytes. Write `q` for a six-bit code, `s` for its signed eight-bit scale and `x` for an activation. Each row and token pair needs the same integer

```text
sum over groups g of s[g] * sum over i in g of (q[i] - 32) * x[i]
  = sum over i of ((q[i] - 32) * s[group(i)]) * x[i]
```

The right side reuses the parenthesized factor across prompt tokens. In the [assembly](../../src/desktop/kquants.S), placing two signed bytes in the high halves of separate 16-bit words multiplies each by 256. A signed `vpmulhw` then discards exactly 16 zero product bits. The remaining 16 bits contain the exact signed product. Its magnitude is at most 4,096. Even the sum of 256 extreme terms is bounded by 134,217,728, safely inside signed 32 bits.

The [driver](../../src/desktop/fold6.cpp) folds eight weight rows at a time and arranges three groups of eight for `vpdpwssd`. Four tokens reuse each load. Floating-point conversion still happens after the complete 256-term integer sum. The final operations use the same rounding points as the compiled reference. One worker reuses its existing tiled scratch space. The GGUF stays unchanged and there is no extra SSD file. The temporary products are **wider** than the stored codes. The saving comes from moving work out of the repeated dot products.

## Turning integer dot products into floats by construction

Each AVX-VNNI lane sums four byte products. Its magnitude fits within 65,536. FP32 represents every integer from 8,388,608 to 16,777,216 exactly. Inside that interval, neighboring positive integers have adjacent bit patterns. Pick the midpoint `B = 12,582,912`, which has FP32 bits `0x4b400000`. We can include those bits in the correction already required to multiply signed weights with an unsigned instruction.

```text
prepared_int = 0x4b400000 - 128 * sum(x_i)
result_int   = prepared_int + sum((w_i + 128) * x_i)
float_dot    = bitcast_float(result_int) - 12582912.0f
```

The subtraction is exact because the result is a representable integer and the inputs stay in the same FP32 interval. The [ordered prompt loop](../../src/desktop/kquants.S) uses `vsubps` in place of `vcvtdq2ps`. It preserves the original sequence of scales, fused multiply-adds and final reduction. The [test](../../tests/kquants.cpp) exercises all 65,280 combinations of a signed weight byte and an activation in [−127,127], and checks the exceptional −128 fallback. This technique applies to these bounded partial sums. Applying it to an arbitrary 32-bit accumulator could give the wrong answer.

### Reusing an activation across two neighbors

In a direct eight-row product each AVX2 register can hold one partial sum for each of eight neurons. There are eight such registers, one for each group of four inputs in a 32-element block. Each register normally needs a separate broadcast of both the inputs and their correction.

The optional diagonal packing swaps the low bit of the neuron and partial indices inside each pair. In register `j`, lane `i` uses neuron `i XOR (j AND 1)` and partial `(j AND ~1) + (i AND 1)`. Both registers in a pair can now share one broadcast of eight input bytes and one broadcast of two correction words. The odd register uses the matching swapped scales. Each lane still tracks the same neuron and partial through all K blocks. At the end, a permutation and two blends restore the original operand order before the last addition. Adjacent lanes contain different data in the [guarded tests](../../tests/kquants.cpp), so a mistaken swap would be visible.

## Sharing Q4_K scale products

A Q4_K superblock stores one pair of deltas for four 64-value groups. The eight output rows of a tile use two scale vectors per input token. The four-token kernel computes the eight products of scales once per superblock and retains them in 256 bytes of worker-local scratch. The same eight vectors serve each of the four groups, saving 24 vector multiplications. The kernel still accumulates every group separately so that rounding happens at the same points. A variable shift of 32 bits clears unused scale lanes during unpacking. This avoids a separate blend without losing any of the six scale bits.

The minimum terms have a useful extra bound. A pair of 32-value groups contributes at most `2 × 32 × 128 × 63 = 516,096` in magnitude. This fits in the exact integer interval around the FP32 midpoint. The assembly starts the word dot products at the midpoint's bit pattern and subtracts the origin after the integer operations. The main term has an extra factor of up to 15. It retains the ordinary integer conversion.

### Tiling without splitting a sum

The [scheduler](../../src/desktop/tiles.hpp) assigns a rectangle of output neurons and input tokens to each job. A worker owns every reduction in that rectangle from the first input channel to the last. Each token cut respects the four-token quantizer. Shorter row strips at the end reduce the chance of a single slow core holding up the next graph operation. This changes which worker handles a sum while preserving every arithmetic dependency. The [Q4_K tests](lossless-tile4.md) matched 47,677,440 scores. The [timing comparison](layouts-tile4.md) keeps the Q6_K optimization active in both runs.

## A different guarantee for greedy vocabulary search

The optional [vocabulary screen](../../src/desktop/screen.cpp) has a narrower purpose than `--exact-pack`. It needs the same winning token. The other scores can be discarded. Use full scores for sampling, penalties, log probabilities and constrained decoding.

Let `w` be a row of the stored vocabulary projection, `a` its three-bit approximation, and `x` the same quantized input used by the reference. The [packer](../../scripts/prepare_screen.py) computes the residual `r = w - a` **after** rounding the approximation's scale to binary16. The dual format stores two radii. Hölder's inequality with two pairs of conjugate exponents gives

```text
|w·x - a·x| ≤ min(||r||₂ ||x||₂, ||r||₃ ||x||₃⁄₂)
```

For each choice of `p` the stored radius includes `2⁻¹² (||w||ₚ + ||a||ₚ)` for roundoff in the two products, and is rounded outward. The CPU inflates the activation norms by another factor of `1 + 2⁻¹⁶`. These allowances assume the supported kernels, bounded scales and at most 8,192 inputs. The extra norm uses the same activation bytes. For a block with signed codes `q` and scale `d`, the sum of the absolute values raised to the 3/2 power is `|d| √|d| Σ |q| √|q|`. Only 128 magnitudes are possible. A lookup table and one square root per block suffice. The activation norm is shared across all vocabulary rows.

The runtime takes one exact score per worker as a lower bound on the winner. A row is dropped only when its upper bound falls strictly below the threshold. Inkling also needs a margin for its final logit cap. Ties remain candidates. The [comparison](screen.md) runs a full reference next to the screen and checks the score bounds, the bits of the rescored rows and all winning ties. Those observations apply to the tested models and inputs. A discarded score is replaced by negative infinity, so this mode cannot reproduce the entire logit vector.

### A tighter bound for correlated activations

The subspace experiment fits a positive diagonal `D` and eight directions `V` from a fixed public calibration passage. It never reads a chat log. The runtime divides the actual quantized activation by the diagonal, then subtracts eight projections in FP64. The coefficients `c` record the projections as they are subtracted. If `h` is what remains, then in real arithmetic

```text
z = D⁻¹x = h + Vᵀc
r·x = (Dr)·h + (VDr)·c
|r·x| ≤ ||Dr||₂ ||h||₂ + ||VDr||₂ ||c||₂
```

This follows by substitution and two applications of Cauchy–Schwarz. It works even for a new subject, another language or directions that are only approximately orthogonal. Calibration affects how many rows survive. The two residual norms cost eight more bytes per row beyond the dual format. The two activation norms are shared by all rows. The measured implementation uses the minimum of all three upper bounds.

The loader checks that the diagonal lies in [¼, 4] and that the Frobenius norm of the directions is at most three. Thus `||z||₂ ≤ ||h||₂ + 3 ||c||₂`. The row-wise rounding allowance is `R = 2⁻¹² (||Dw||₂ + ||Da||₂)`. The packer adds `R` to the first radius and `3R + 2⁻³² ||Dr||₂` to the second. The runtime pads the measured remainder norm by `2⁻³² ||x||₂` for division and residual updates before applying the usual outward norm factors. These are conservative allowances for the supported shapes and scales. The [shadow tests](screen.md) check the actual bounds against the full CPU scores.

## What the checks establish

The [preparation script](../../scripts/prepare_palette.py) reconstructs the original signed bytes and scale bits with an independent decoder. The [native tests](../../tests/kquants.cpp) compare dot products against the upstream implementation, including exceptional inputs and guard regions. The [same-input checks](lossless-checks.md) compare complete vocabulary vectors at 192 positions per model. Each of three Inkling configurations is compared with the same reference, so the total of 162,910,848 paired float comparisons covers 384 distinct model positions. The [interleaved benchmark](layouts.md) separately checks full generated token sequences.

The [additional checks](lossless-extra.md) compared 258,265,728 more paired scores for the Q5_0 tables, BF16 and Q8_0 layouts and their combinations. Those variants reuse the same 384 model positions. The [additional timing trials](layouts-extra.md) rotated four configurations through eight rounds per prompt and output length.

The [combined layout checks](lossless-combined.md) tested the new joint dictionaries on Inkling and simultaneous upper-word and BF16 packing on Qwen4. These comparisons also used the same 384 positions. All 258,265,728 paired scores matched. The [combined timing trials](layouts-combined.md) include the cost of looking up both the scale and the codes during generation.

The [native Q6_K tests](../../tests/fold6.inc) exhaust all 16,384 combinations of a six-bit code and a signed scale. They also compare full matrix products to the linked tiled kernel with odd tails, padded destinations and direct or converted activations. The [Qwen3.8 run](lossless-fold6.md) compared 47,677,440 scores after prefixes of 32, 248 and 509 tokens. Every score matched bit for bit.

In [six paired rounds](layouts-fold6.md) with 512 input tokens and 16 output tokens, folding reduced median time to first token from 9.50 to 8.36 seconds and total time from 12.58 to 11.44 seconds. All 12 long-prompt pairs across the two output lengths finished sooner with folding. On this processor the CPU launcher enables it for Qwen3.8. To repeat the paired comparison run `python scripts/bench_layouts.py qwen38 --rounds 6 --out local-runs/fold-repeat`.

These checks test numerical identity on the measured build and inputs. They cannot establish equality with an unavailable training checkpoint. Vocabulary screening, projected drafting and regrouped prompt sums have separate accuracy and timing tests.

The approach builds on the project's [standalone BF16 packing](../../BF16.md), and on the idea of decoding tiles directly in the compute kernel explored in [Unweight](https://research.cloudflare.com/papers/unweight-2026.pdf) and [lossless tile compression](https://arxiv.org/abs/2606.15789). The timings here come from this desktop.
