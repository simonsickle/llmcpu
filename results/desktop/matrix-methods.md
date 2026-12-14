# What stays exact when the CPU does less work?

The reference for these experiments is **the local GGUF on the pinned CPU runtime**. Its Q4_K, Q5_0, Q6_K, Q8_0, BF16 and FP32 tensors already reflect upstream choices. This project cannot recover information that was removed before that file was distributed.

| Method | What must agree with the reference | What may change |
|---|---|---|
| [Reversible packing](reversible.md) | Every represented weight and every final score | Bytes read, CPU instructions and traversal order across independent rows |
| Reordered kernels below | Each required FP32 result, including recurrent state | Scheduling, independent partial products and scratch layout |
| [Bounded output search](#a-smaller-matrix-that-can-rule-out-losing-tokens) | All winning ties for a supported greedy request and the bits of retained scores | Losing rows may be marked −∞ |
| [Grammar row selection](#a-mask-from-the-grammar) | All legal token scores after applying the grammar | Illegal rows can be skipped |
| [Speculative vocabulary](#using-recent-target-scores-to-propose-tokens) | The main model decides which tokens to commit | Draft scores, proposed token IDs and number of rejections |
| `--fast-prefill` | Same model and expert count | The order of FP32 additions changes. This can change the answer. |

Speed comes from doing less work **on the actual path to the answer**. A smaller file can be slower if it needs expensive unpacking or produces too many uncertain candidates. The [paired measurements](layouts-combined.md) rotate execution order and compare generated IDs. The [same-input checks](lossless-combined.md) compare every vocabulary score before later token choices can obscure a difference.

## A smaller matrix that can rule out losing tokens

Let `w` be a vocabulary row, `a` its stored estimate, `x` the same quantized hidden vector used for the original dot product, `D` a positive diagonal, and `V` eight directions. The [subspace bound](reversible.md#a-tighter-bound-for-correlated-activations) uses `u = D(w−a)` and the decomposition `D⁻¹x = h + Vᵀc`. For each row the runtime has a cheap score estimate and an upper bound on what the original score could be. A promising eligible row on each worker is scored exactly to set the threshold. All comparisons that discard a candidate are strict.

### Fitting scales with an eight-dimensional solve

The fitted variant uses exactly the same 14 bytes per 32 coefficients as the uniform three-bit estimate. The offline [fitter](../../src/desktop/fit_screen.cpp) seeks to minimize

```text
F = ‖u‖₂² + 15 ‖Vu‖₂².
```

This penalizes errors that resemble typical activations. Each block starts with seven choices of scale and sign. For any fixed integer block `q`, least squares chooses `s = (qᵀD²w)/(qᵀD²q)`. The assembly ranks candidates by the explained energy `(qᵀD²w)²/(qᵀD²q)`. A zero block contributes no column.

To refine the scales together, let `B` have one column per nonzero block, equal to `Dq / ‖Dq‖₂` on its own coordinates and zero elsewhere. Because the blocks are disjoint, `BᵀB = I`. Set `A = VB`. If `u₀` is the ordinary least-squares residual and `y` changes the normalized scales, the gradient at the optimum gives

```text
(I + 15 AᵀA)y = 15 AᵀVu₀
y = Aᵀ (I/15 + AAᵀ)⁻¹ Vu₀.
```

The second form follows by multiplying out the first. The code uses Cholesky on an 8 × 8 positive definite matrix. The cost of building it grows linearly with the number of blocks. The fitter alternates four scale solves with three integer coordinate passes. The [packer](../../scripts/prepare_screen.py) rounds the chosen scales to binary16 **before** computing all error radii. The optimizer can miss its ideal solution without invalidating the bound. A [test](../../tests/test_desktop.py) compares the fitted scales to a separate full least-squares solve for the stored codes.

### Trying fewer bits in less important columns

Within each 32-value group, the eight largest diagonal entries get a three-bit code in `[−4,3]`. The other 24 coordinates use `{−4,−2,0,2}`. Both alphabets share the same scale and zero point. Each group needs nine bytes of indices and two of scale. The activation is permuted once per worker, with stable ties, entirely inside a group that shares the same input scale.

For the last four two-bit fields the [assembly](../../src/desktop/kquants.S) duplicates a byte into a word and uses two shifts implemented with a mask and alternating integer multipliers. The high-plane integer products stay shifted until after `vpdpbusd`. The exact scoring path uses the original order.

This smaller estimate left **25.29%** of Inkling and **49.27%** of Qwen4 rows for final scoring on the [full mixed test](screen-mixed.md). The [uniform three-bit subspace version](screen.md) left **0.296%** and **9.687%**. Several mixed steps required almost all rows. Reporting the file size alone would miss this cost.

### Encoding the intercept in the scale

Use a four-level grid with a different offset per 32 weights. Set `b = 16 + (bits(S) & 15)` where `S` is a stored binary16 scale. For a two-bit code `q` the estimate is `S (16q − b) / 16`. This costs eight bytes of codes plus two bytes of scale. The three-bit estimate costs fourteen bytes. Both still need per-row bounds and the original matrix.

The [offline fitter](../../src/desktop/fit_screen.cpp) alternates assignments with a weighted affine fit, snaps the offset to sixteenths and solves for the scales with the same eight-direction objective. A constant label makes the normal equations singular. It gets a constant column so the next solve can still fit its mean. The [encoder](../../scripts/prepare_screen.py) compares neighboring finite half encodings with the required low bits, including transitions between exponents. It recomputes every radius after storing those bits. Shrinking a step's mantissa trades scale precision for a better offset, so this encoding alone cannot reconstruct the original weights.

The inner loop uses `Σ (16qᵢ − b)xᵢ = 16 Σ qᵢxᵢ − b Σ xᵢ`. One activation sum serves every row in the block. The [AVX-VNNI kernel](../../src/desktop/kquants.S) masks four two-bit fields in place, forms integer dot products and corrects the shifts before applying the scale. The centered numerator lies between −31 and 32. With 32 signed bytes the absolute sum is at most 131,072. Scaling by 1/16 is a binary shift. The three error tests still refer to the same input. A sign refinement, when enabled, uses the residual of the stored two-bit approximation.

In 576 positions per model the [two-bit estimate](screen-affine.md) kept 28.801% of Inkling rows and 54.846% of Qwen4 rows for full scoring. [Checking one residual sign per weight](screen-affine-sign.md) reduced those fractions to 0.700% and 16.013%. All 258,265,728 score bounds passed on each run. The smaller first pass can still cost more overall. The [fitted three-bit alternative with signs](screen-sign.md) kept only 0.011% and 0.184%, respectively.

In the [three-trial latency comparison](latency-affine.md), all 96 CPU screen trials returned the same token IDs as the CPU control using reversible weights. For Qwen4 with 32 input and 128 output tokens, the three-bit fit finished in 5.514 s, two bits in 6.060 s, and two bits with sign refinement in 5.556 s. At 512 input and 128 output tokens, two bits with signs had the lowest median at 7.606 s. The variants ran in groups, so small differences warrant interleaved tests before changing a preset.

### Separating one shared direction from the small matrix

[Softmax Reparameterization for Output-Head Quantization](https://arxiv.org/abs/2609.31291) subtracts a multiple of the vocabulary mean from each row. Our experiment gives each row its own coefficient. That can change the order of scores, so the decoder puts the correction back before screening. The [encoder](../../scripts/prepare_screen.py) samples up to 8,192 equally spaced rows of `W` and uses six power iterations on `(W D)ᵀ(W D)`. It applies the two smaller products in succession. It never forms the square matrix.

Let `v` be the resulting unit vector and `u = D⁻¹v` the shared FP32 vector. The encoder projects each original row onto `u` in the diagonal metric and rounds the coefficient `aᵢ` to binary16. It fits the two-bit grid to `wᵢ − aᵢu`. The estimate of the score is `bᵢ·x + aᵢ(u·x)`, where `bᵢ` is the packed two-bit row. For Qwen4 the additional file space is 8,192 bytes for the shared vector and 496,640 bytes for the coefficients.

The [assembly](../../src/desktop/kquants.S) projects the original quantized activation in FP64 once per worker, rounds to FP32 and restores eight estimates per FMA. Every norm and sign test uses the residual of the stored representation. The rounding allowance uses the sum of the magnitudes of `wᵢ`, `bᵢ` and `aᵢu`, so cancellation between the last two cannot conceal numerical error. Singular vectors affect how many rows survive the bound. The proof needs no spectral approximation assumption.

### Sharing a parity bit among eight weights

[QuIP#](https://arxiv.org/abs/2402.04396) uses structured codebooks to quantize weights. The CPU experiment here uses a small grid designed for byte dot products and one AVX2 permutation. It applies only to the auxiliary vocabulary search. Each 32-weight block has four groups of eight. For a two-bit field `qᵢ` in group `g` and a single parity `p_g` shared by the group, the estimated weight is

```text
aᵢ = S (4 qᵢ + 2 p_g − 7)          qᵢ ∈ {0,1,2,3}, p_g ∈ {0,1}.
```

The eight weights can sit on either of two grids. The fitter evaluates both at the current slope, selects the lower weighted squared error for each group and refits the slope over all 32 entries. The eight-direction solve and coordinate updates then preserve the chosen parities. The original output row also has the rank-one component described above.

**A sign replaces the fourth bit.** Simultaneously replace `qᵢ` with `3−qᵢ`, `p_g` with `1−p_g` and `S` with `−S`. This negates both factors, leaving every estimate unchanged. The encoder can therefore force `p₃ = 0`. It chooses the nearest finite binary16 scale whose three least significant bits encode the remaining parities. This last rounding can change the estimate. The [encoder](../../scripts/prepare_screen.py) decodes the stored values before bounding the error. The ten bytes per group of 32 include all 64 field bits and the 16-bit scale. The original matrix, row bounds, rank-one component and optional sign residual have separate costs.

**One lookup supplies the correction.** For the four signed activation sums `t_g`, each worker builds the following table once per input block.

```text
C[p] = −7 (t₀ + t₁ + t₂ + t₃) + 2 (p₀ t₀ + p₁ t₁ + p₂ t₂)
Σᵢ (4 qᵢ + 2 p_g − 7) xᵢ = 4 Σᵢ qᵢ xᵢ + C[p]
```

Every table entry is a sum of 32 terms with coefficient −7 or −5 and magnitude at most 128 before multiplication. Its magnitude is bounded by 28,672, so eight signed 16-bit entries fit in the spare bytes of a 64-byte activation block. `vpmovsxwd` widens them. `vpermd` uses the three low bits of each row's scale to fetch eight integer corrections at once. The integer identity is exact for the stored approximation. The greedy guarantee still comes from the bound and full rescoring. Run the [checker](../../scripts/check_screen.py) and [client benchmark](../../scripts/bench_desktop.py) separately.

### Reading one extra bit only for uncertain rows

The optional second pass stores `σ = sign(u)` and one binary32 scale `β = mean(|u|)` per row. For a fixed sign vector this scale minimizes `‖u−βσ‖₂²`. The residual file stores a radius computed from the **rounded** scale. Its manifest binds it to both the source output weights and the base estimate. The launcher verifies file identities on open. `--verify` also hashes the contents.

Only the activation remainder `h` needs a new representation. Choose `L` from its largest absolute value and form signed bytes `t` by rounding `h/L`. This single vector is shared across all candidate rows. Substitution gives an exact identity in real arithmetic for **any** such approximation

```text
uᵀD⁻¹x = βL σᵀt + uᵀ(h−Lt) + (u−βσ)ᵀLt + (Vu)ᵀc.
```

The first term corrects the score. Bound the other three with Cauchy–Schwarz

```text
center = aᵀx + βL σᵀt
radius = ‖u‖₂ ‖h−Lt‖₂ + ‖u−βσ‖₂ ‖Lt‖₂ + ‖Vu‖₂ ‖c‖₂.
```

The implementation retains the base rounding allowances. In particular `‖h‖₂ ≤ ‖h−Lt‖₂ + ‖Lt‖₂`, so the original allowance multiplying `‖h‖₂` is covered when applied to both pieces. The three measured lengths are rounded outward, and the first includes the FP64 remainder allowance. These guards refer to the particular kernels, widths and scales checked by the [runtime](../../src/desktop/screen.cpp).

A byte encodes the signs of eight values 32 positions apart. Place each bit in position seven and use it as an unsigned 0 or 128 multiplier for a signed activation. Three integer accumulation chains fit in the volatile vector registers on Windows. A final arithmetic right shift recovers the sum at positive positions. At width 8,192 the magnitude is bounded by `8192 × 128 × 128 < 2³¹`. Subtracting the activation sum from twice this partial sum gives `σᵀt`. The fallback uses the original GGUF dot product if either pass is inconclusive. In shadow mode the CPU checks **every** first bound, every executed second bound, the retained FP32 scores and all possible winners.

### Sharing verification and splitting survivors by rank

The three-bit assembly can unpack a tile for two input columns in a verification batch. With `--screen-quad` the CPU keeps four accumulators in registers and reuses each decoded tile and scale for four independent VNNI products. The tail of an odd batch still uses pairs and single columns. Each column keeps its own signed activation, integer bias, scale, accumulation and error interval. A worker can screen one valid column on its own if its neighbor needs the reference path. A rejected guess still costs a column. The shadow test reconciles every group with the sampler's match count, including replays after checkpoint restoration.

For long speculative groups the [cache schedule](../../src/desktop/screen_rows.hpp) limits the live code strip to 256 KiB. Each caller prepares 16 activation columns in private scratch. Up to four groups of four use the same strip before advancing to the next. Each worker still computes its best candidate across its complete original range. An incomplete last strip or group uses only the rows and positions it owns. The [native checks](../../tests/kquants.cpp) compare all 16 tail sizes with independent single-column results.

`--screen-balance` first lists surviving rows. Four adjacent radii per row are multiplied by the same four input norms. AVX2 shuffles arrange eight rows into vectors for two minima, a sum and the final upper bound. Ties and nonfinite upper scores remain candidates. An eight-bit keep mask selects eight byte offsets from a 2 KiB table. The next store advances by the mask population, so each producer writes a sorted list within its own slice.

With `m` surviving rows and `p` consumers, worker `i` owns ranks `floor(im/p)` through `floor((i+1)m/p)−1`. Its dense output span starts at the first selected ID of that rank and ends before the next worker's first ID. The first and last spans also cover the unused ends. With no survivors the fill uses equal row ranges. Workers cannot erase one another's scores. [Partition tests](../../tests/screen_rows.inc) cover every eight-bit mask, cutoffs at the boundary, a single winner, uneven producer and consumer counts and nonfinite estimates.

On Qwen4 the `--screen-prefetch` variant reuses that ordering to request cache lines for row `ids[j+2]` while computing `ids[j]`. One gap between survivors can cover thousands of physical rows. At the end of a slice it only hints the current row. A sign correction uses small private lists of the final survivors so that the shared partitions remain valid.

In the [prefetch checks](screen-pick.md) all 286,064,640 bounds held and all 12,059,901 retained scores matched. The [four-way timing comparison](layouts-pick.md) ran eight rounds per case. At 32 → 128, the complete head took 6.083 seconds, fitted search took 5.747, the balanced schedule took 5.709 and prefetch took 5.682. At 512 → 128 the fitted search alone was slightly faster than adding prefetch. The gain from estimating scores was more consistent than the difference between schedules.

The Q8_0 dot multiplies shifted bytes `w+128` by signed activations `x`. For each four-element lane a worker prepares the integer bias `−128 Σx` once. AVX-VNNI adds `Σ(w+128)x`, giving exactly `Σwx`. The same FP32 mantissa trick as in the [ordered matrix panels](reversible.md) converts this sum. Scales, FMA order and reduction order agree with the original Q8_0 dot. An exceptional activation containing −128 takes the ordinary path. Use the [score checker](../../scripts/check_screen.py) before [timing whole requests](../../scripts/bench_layouts.py).

For multi-token verification the runtime binds the eligible target sampler to its own context. Draft samplers cannot enable a partial projection or use the target's fast greedy scan. Every shadow pass records the number of proposed and accepted tokens, the actual rollback capacity, and whether the server restored a checkpoint. A replay repeats some verification work without producing new proposals. The [checker](../../scripts/check_screen.py) reconciles the recorded group sizes with the request totals and includes those repeated columns when validating bounds.

## Arithmetic with a fallback

### Faster RMS reductions when both orders round to the same result

The [RMS kernel](../../src/desktop/rms.cpp) forms each FP32 square and widens it to FP64. Sixteen lanes can add independent groups. Reordering the additions could change the low bits of the sum. The next operation only needs the rounded FP32 mean.

For nonnegative squares and round-to-nearest, use the usual summation error factor `γ = (n+1)u / (1−(n+1)u)`, where `u = 2⁻⁵³`. See [Higham, The Accuracy of Floating Point Summation](https://nhigham.com/wp-content/uploads/2023/10/high93s.pdf). Both the sequential and vector means differ from the real mean by at most this relative factor under the checked conditions. Consequently their difference is at most `2γ/(1−γ)` times the vector mean. At the supported lengths through 65,536, `(n+4)2⁻⁵⁰` is larger.

The code casts the two endpoints of this wider interval to FP32. If the bits agree, any possible sequential result rounds to that same FP32 number. A midpoint, unsupported shape or exceptional value takes the sequential reduction. The [tests](../../tests/rms.inc) include ambiguous intervals. Inkling also benefits from distributing independent rows across workers when the second dimension is one.

### Vector gates with scalar correction

The library's actual FP32 result is the reference. A polynomial that is accurate on average can still change a token. Two experiments verify every eligible FP32 magnitude and both signs at startup. Values outside the checked domain use the library. Validation failure disables the affected shortcut. The cost is paid once per process and reported separately from warm request latency.

**Inkling.** The controller uses many `tanhf` calls. The [assembly](../../src/desktop/kquants.S) uses rational approximations below one, with numerical coefficients from the public [Open64 libacml_mv tanhf source](https://third-party-mirror.googlesource.com/open64_libacml_mv/%2B/fb23db2afae06caf1e0b13cd08d27e2d4ff17530/src/tanhf.c). Above one it reduces `2|x|` by multiples of `ln(2)/8`, reconstructs the exponential using split powers of two and a polynomial, then applies `1−2/(1+exp(2|x|))`. The [index builder](../../src/desktop/gate.cpp) tests both signs of every binary32 magnitude in `[2⁻¹²,10)`. Any mismatch through one disables this version. For larger values it marks the hash of each exceptional magnitude in a 16 KiB bitset. A collision costs a scalar call. No exception can escape by colliding. The approach takes inspiration from [RLIBM's focus on rounding intervals](https://arxiv.org/abs/2104.04043).

**Qwen4.** The [four-stream mixer](../../src/desktop/hyper.cpp) groups 128 adjacent coordinates, keeps the order of the four weighted additions and probes for fused versus separate multiply-adds. Its scalar mode keeps `expf`. Its optional vector mode evaluates `exp(−g)` as `2ⁿ P(−g−n ln 2)`. The low bits of a biased binary64 number encode the nearest integer `n`. Shifting them by 52 adjusts the exponent directly. `P` interpolates the exponential at nine Chebyshev nodes.

Narrowing a normal binary64 value to binary32 drops 29 bits. Center those bits on the rounding midpoint and test a distance of `2⁻¹⁰` binary32 ULP. A lane within that distance takes the original scalar function. The margin alone is a heuristic. The backstop is an exhaustive comparison of the **corrected** operation over 285,212,672 inputs with `2⁻¹² ≤ |g| < 32` on the current library. The [independent sweep](../../tests/hyper.inc) changes lane placement and includes interval boundaries, infinities, NaNs and guard regions.

## Keeping the reduction order while sharing work

**Recurrent state.** For Qwen's gated delta update, write `Aₜ = round(dₜ Sₜ₋₁)`, `pₜ = dot(Aₜ,kₜ)`, `Sₜ = fma(kₜ,βₜ(vₜ−pₜ),Aₜ)`. The [pipelined implementation](../../src/desktop/delta.cpp) visits the updated state once for the current output and the next step's decayed state and key projection. It preserves the original chains within each dot product and stores the final state before applying any later decay. Replaying a partially accepted sequence still produces the committed state.

**Attention.** Two or three query heads can share each widened FP16 key and value. The [grouped kernel](../../src/desktop/grouped_attention.inc) issues independent FP32 score accumulations and online softmax updates. The value pass follows the original order of rescaling and accumulation. It retains each head's chunk boundaries even when a verification pool has more workers. A masked or missing key is never required. [TileKV](https://arxiv.org/abs/2612.12029) also targets repeated reads on CPUs. Here the hardware provides F16C and AVX2. The stored cache stays in its original precision.

**Record layout.** For a pair of Q4_K subblocks, four six-bit integers fit into a 24-bit record `a | c<<6 | d<<12 | b<<18`, where `a,b` are multipliers and `c,d` are minimum corrections. The decoder can recover them with shuffles, masks and packed high-half multiplies. The [independent record decoder](../../tests/records.inc) tests every reconstructed field. On this implementation the original layout stays mapped for prompts. The extra RAM and warm timing differences are in the [paired results](layouts-records.md).

**Two rows per byte.** The [paired-nibble kernel](../../src/desktop/kquants.S) packs a four-bit coefficient `L` from row `r` and `H` from row `r + 4` at the same input coordinate into `P = L + 16H`. For signed activations `x`, AVX-VNNI computes `dot(P,x)` and `dot(P & 15,x)`. Their difference divided by 16 is exactly `dot(H,x)`. This saves one mask per vector. Each lane sums at most 16 products, so the magnitude of the first sum is at most `16 × 255 × 128 = 522,240`, well inside signed 32-bit arithmetic. Each isolated four-bit sum is at most 30,720 in magnitude, so the next signed 16-bit pack is exact. The original scale products, minimum corrections and floating-point reduction follow.

The packer exchanges two nibbles between bytes `a,b` by computing `t = ((a >> 4) XOR b) & 15`, then `a XOR= t << 4` and `b XOR= t`. Applying this exchange twice recovers the source. This changes which coefficients share a byte. The size stays fixed. The [guarded packing test](../../tests/records.inc) also constructs the expected bytes with independent masks. The [full-model score check](lossless-split.md) compared 117,873,536 FP32 values across Qwen4, Inkling 2 and Qwen3.8 with zero bit differences. The in-memory copy competes with other uses of RAM and takes time at startup.

In the [three-way comparison](layouts-split.md), the original, records and paired kernels produced the same output IDs in all 36 rounds. Records finished sooner than the original in 28 of 36 comparisons, including all twelve on the dense model. Paired nibbles beat the original 15 times. At 32 → 64 on Qwen4 the medians were 3.168, 3.140 and 3.147 s. At 256 → 48 on Qwen3.8 they were 14.001, 13.936 and 14.548 s. The additional 8.87–16.88 GiB per server and 0.84–2.17 s to populate it make either layout a workload-specific option.

The [pinned-core measurements](cache.md#paired-q4_k-dot-products) show where the arithmetic matters. With width 2,048 and 576 KiB of weights, one P-core ran the paired kernel 1.228× as fast as the original. At 72 MiB it ran 1.008× as fast. The E-core ratios were 1.150× and 1.144×. The same number of bytes must still cross the memory bus. To repeat the experiment, run `check-kquants --bench-records 0x4` and `check-kquants --bench-records 0x10000` separately on this machine.

**Native Q4_K scale headers.** Both 12-byte records fit in a single 32-byte load that starts four bytes earlier, within the current block. The first record then lies in the low 128-bit lane and the second in the high one. Separate shuffle masks place the six-bit scales, four-bit pairs and two-bit high fields, then duplicate the scales and interleave the minima in the lane order of the packed dot products. [All 36 output comparisons](kernel-fields.md) matched. The individual dot products ran faster in isolation but the whole-request differences varied with the prompt.

### Keeping an expert on one core

The [Fuse-All MoE paper](https://arxiv.org/abs/2611.17857) demonstrates how fixed output slots allow an expert schedule to change without changing the routing decision. Its measurements concern TPUs. Here, an ordinary CPU worker owns the intermediate values for a small group of tokens.

A selected Qwen4 expert uses two 2,048 × 512 matrices and a 512 × 2,048 down projection. Its three Q4_K matrices total 1.6875 MiB. The [joined path](../../src/desktop/expert_pipe.cpp) takes one quantized input through both initial products. The same worker computes SwiGLU, quantizes the intermediate once and writes the final row at the router's original slot. On a single token with eight workers, each worker handles one expert and needs about 9 KiB of private intermediate space. The model still applies the router weights and combines the results in its original order.

At widths two through eight, each worker reads the same immutable assignment list. Repeated IDs can share one matrix stream across up to four vectors. Jobs are assigned largest first. A job costs one unit for the weight stream plus one per vector in this heuristic. A poor assignment can delay the last worker. The original graph remains the default. To test this path, set `LLMCPU_Q4_PIPE` to the largest enabled width from one to eight. Only the Qwen4 architecture, exact matrix dimensions, AVX-VNNI and the original CPU repack format qualify. LoRA, external scales, precision overrides, callbacks, training and cache slot remapping keep the original operators.

The [native test](../../tests/expert_pipe.inc) compares 2,359,296 intermediate FP32 outputs using padded strides, masked experts, one through eight tokens and four worker counts. The [decode comparisons](lossless-pipe.md) covered 47,677,440 model scores. The [grouped comparisons](verification-pipe.md) added 190,709,760 paired scores over two prompt histories at widths 2, 3, 4, 5, 7 and 8. Every compared bit matched. These products still move the selected weights through the cache. Reducing the number of barriers cannot remove that cost.

In [eight interleaved rounds per case](layouts-pipe.md), keeping an expert on one worker saved 3.82% at 32 → 64, winning all eight pairs. The median first token was 248 ms, the generation rate was 22.18 tokens/s and the request took 3.091 s. At 512 → 64 the median paired saving shrank to 0.36%, with five wins. This mode only changes the one-token graph in that comparison. The different first-token times for prompts longer than one token reflect run-to-run variation.

The verification comparison held proposal counts, acceptance counts and output IDs fixed in all 36 pairs. With [one guess](layouts-pipe-mtp1.md), median paired savings were 0.66% at 32 → 64 and 1.74% at 256 → 64. With [three guesses](layouts-pipe-mtp3.md) they were 1.27% and −0.34%. With [seven guesses](layouts-pipe-mtp7.md) the joined graph lost 0.94% and 1.43%, losing all six longer-prompt pairs. Giving an entire expert to one worker can leave it finishing while other cores wait. Keeping one expert together is most promising for single-token decoding here.

### Qwen4 sparse attention

[Qwen4's row-list builder](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/models/qwen4exp.cpp) collects pools of keys selected by a group of queries. Its downstream operations depend on the set of pool IDs and which entries are visible. This gives two useful bounds.

1. Suppose a group has `g` queries, `p` available pools, at most `k` picks per query, `b` cells per pool and `e` extra cells per query. The union occupies at most `b min(p,gk) + ge` slots. Round that up to a multiple of 256 **once**. For 512 pools of four cells, eight queries, 512 picks and three extra slots each, this is 2,304 instead of 18,432. Overlapping picks are represented once. The final list and each query's mask keep their original order.
2. When `k = p`, sorting every score only permutes the full set. The grouped builder traverses by pool ID and the single-query builder sorts the IDs. Supply them in ascending order. Their only test on a pool score is `score > −∞`. For a finite pre-mask score this gives the same result as widening the original binary16 mask. The [CPU implementation](../../src/desktop/qsa.cpp) checks the magnitudes of all 128-dimensional queries and keys and all four head weights using AVX2. Up to 2³⁰ per input, the dot magnitude stays below 2⁶⁸ and the weighted sum below 2¹⁰¹. A finite half mask cannot overflow that sum. Nonfinite or oversized operands send the worker back to the full indexer. Once `k < p` the ordinary ranking matters again.

The mask shortcut is private to these consumers. It does **not** preserve the numerical values of the unused intermediate ranking scores. It keeps the model's token scores as the equality target. A callback that requests intermediate tensors disables the shortcut. [Native checks](../../tests/qsa.inc) compare the final lists and masks against the original graph with one, three and eight workers and check the removed padding too.

The [cache strip](../../src/desktop/cache_attention.inc) uses the same order inside each attention sum. A worker owns a group of eight queries and two, four or eight heads. A strip of 32 half-precision keys plus values occupies 32 KiB at width 256. [Assembly](../../src/desktop/kquants.S) reads eight visibility masks, extracts bits in increasing cell order and detects any unsupported mask. A bitwise union of zero skips the strip. Otherwise, adjacent queries with identical masks share a list of addresses. Each head retains its running maximum, denominator and value vector. On an exceptional mask or score the worker recomputes every entry it owns. [Tests](../../tests/cache_attention.inc) cover disjoint masks, holes, repeated cells, fully masked groups and fallback.

[FlashAttention](https://arxiv.org/abs/2205.14135) motivates sizing an attention tile to fast memory. [THiS](https://arxiv.org/abs/2612.12722) explores tile-major reuse across sparse query heads. The CPU path here uses the original model's selected cells and never drops an entry based on a guessed attention weight.

### Sharing a reversible BF16 lookup

A 98-byte record holds 64 low bytes, 32 bytes of four-bit high-byte indices and one two-byte offset into a table of paired dictionaries. The selected dictionaries recover the original high bytes. This representation uses 23.44% fewer bytes before table storage. The [new loops](../../src/desktop/kquants.S) reconstruct the FP32 operands in registers and reuse each one across two or three proposed positions. Each position retains four independent accumulators and the single-token reduction order. Four positions use two pairs.

The [fixed-history comparison](verification-bf12.md) checked 333,742,080 Qwen4 scores against ordinary one-token evaluation. All score vectors and all winners matched at seven widths and three prefix lengths. Both timing variants used the compact files and the same Q8_0 transposition. Every output ID and the numbers of guesses offered and accepted also matched.

| Draft cap | Grouped wins out of 12 | 32 → 64 end s, original → grouped | 256 → 64 end s, original → grouped |
|---|---:|---:|---:|
| [1](layouts-bf12-mtp1.md) | 7 | 2.420 → 2.388 | 3.693 → 3.733 |
| [2](layouts-bf12-mtp2.md) | 6 | 2.322 → 2.252 | 3.494 → 3.552 |
| [3](layouts-bf12-mtp3.md) | 10 | 2.230 → 2.181 | 3.657 → 3.593 |

The third cap won every 256-token pairing. The smaller caps lost time on that prompt. The runs used fixed caps and offer limited evidence for adaptive requests that switch widths as the answer progresses.

### Sharing scales across two tokens

Two tokens can use opposite 128-bit halves of one AVX2 register. For 32 weights per block the [assembly](../../src/desktop/kquants.S) duplicates the first 16 weights into both halves, computes four-byte VNNI sums for each token, then repeats with the second 16 weights. The two inputs share a vector of scale products while keeping each original accumulation and reduction order. Prepared activations take 80 bytes per token per block, down from 96. Four-token checks use two such pairs. A signed activation of −128 takes the original path.

The paired kernels are experimental. `LLMCPU_Q8_DUAL=1` tests two inputs, `2` tests four and `3` tests both. In the [one-guess](layouts-fresh-dual2.md) and [three-guess](layouts-fresh-dual4.md) Qwen4 runs, all 24 pairs matched output IDs, proposed counts and accepted counts. At 32 → 64 the median paired time savings were 1.87% and 0.14%. At 256 → 64 they lost 11 of 12 pairs, with median slowdowns of 3.13% and 2.73%. The default keeps the original layout.

The first experiment also found that the draft carried a hidden vector from the preceding request into position zero. This changed decisions in subsequent drafts even with prompt caching disabled. Both measured binaries clear that row before processing a new sequence. Continuations keep their predecessor. The [request test](../../scripts/check_draft_state.py) found repeatable answer hashes, counts and confidence at six decimal places across [932 windows on 40 requests](draft-state.md), covering both Qwen models with full and recent vocabularies.

### Transposing only the small input

Instead of splitting a vector between positions, place corresponding four-byte stripes of two or four activations next to one another. The low half holds the first 16 coordinates and the high half holds the next 16. Repeating one weight stripe with `vpshufd` now lets every stripe use the **same vector of scale products**. A group of four fits into 288 bytes per block, including the integer corrections and all four scales. The kernel writes each answer to its original row, even when the output vectors are unrelated in memory. The model stays in GGUF order.

[All 95,354,880 scores matched](verification-transpose.md) for two- and four-position Qwen4 groups. With [one guess](layouts-transpose1.md), completion took 2.423 s at 32 → 64 and 3.716 s at 256 → 64. Those are median paired savings of 8.02% and 5.50% against the original kernel with the same predictions. Initial delivery was slightly slower at both lengths. With [three guesses](layouts-transpose3.md), median completion fell from 2.401 to 2.194 s and from 3.895 to 3.591 s. The transpose won all 12 of those pairs, with identical token IDs and counts of proposals and acceptances. At 32 → 64 the median time to first token fell from 286 to 252 ms and decoding rose from 29.61 to 32.25 tokens/s.

**Handling partial groups.** For three positions, the kernel shares a weight between an interleaved pair and one ordinary vector. At length five or six, a panel of four shares the weight with a single vector or pair. Two groups of four reuse every shuffled weight stripe at lengths seven and eight. At seven the code duplicates an input pointer and omits the eighth output entirely. A signed −128 in either panel selects the original operations before any results are stored. [All 333,742,080 scores matched](verification-join.md) across widths two through eight, with prefixes of 1, 248 and 509 tokens. The one-token prefix requires the new kernel to run on the continuation itself.

The transposed kernels won **81 of 84 paired requests**. One position in each group holds the committed token. The remaining positions hold guesses. Each row compares two layouts at the same proposal limit. We measured the rows in separate sessions, so differences between rows also include run-to-run variation. Savings are the median of six paired reductions in time to the last token. Counts and token hashes match within each case.

| Positions | Input panels | 32 → 64 end s | Saved | Wins | 256 → 64 end s | Saved | Wins |
|---:|---|---:|---:|---:|---:|---:|---:|
| [2](layouts-transpose1.md) | 2 | 2.423 | 8.02% | 6/6 | 3.716 | 5.50% | 5/6 |
| [3](layouts-join2.md) | 2 + 1 | 2.266 | 7.93% | 6/6 | 3.539 | 4.65% | 6/6 |
| [4](layouts-transpose3.md) | 4 | 2.194 | 9.62% | 6/6 | 3.591 | 7.79% | 6/6 |
| [5](layouts-join4.md) | 4 + 1 | 2.342 | 12.95% | 6/6 | 3.947 | 7.73% | 6/6 |
| [6](layouts-join5.md) | 4 + 2 | 2.631 | 10.62% | 6/6 | 4.012 | 5.72% | 5/6 |
| [7](layouts-join6.md) | 4 + 3 | 2.724 | 8.99% | 6/6 | 4.256 | 7.94% | 6/6 |
| [8](layouts-join7.md) | 4 + 4 | 2.869 | 9.47% | 6/6 | 4.632 | 6.64% | 5/6 |

Packing the input helped even when asking for more guesses slowed the whole request. A short prompt with four positions completed in 2.194 seconds. Eight positions took 2.869 seconds despite beating the corresponding eight-position control. To measure a time-dependent choice, use `scripts/bench_layouts.py qwen4 --trim-mtp 7 --inputs 32 256 --outputs 64 --rounds 8`. Its controller can change the guess count as costs change. Output hashes must still match.

**Automatic guess counts.** When the controller can stop early, a cheaper verification can also change how much to propose. At a [seven-guess limit](layouts-rolling7.md) enabling every transposed width won 16 of 16 pairs. At a [fifteen-guess limit](layouts-rolling15.md) it won 15 of 16. The table compares medians with all seven widths off and on. The per-request checks require identical generated token IDs. Proposal counts can differ.

| Limit | Input → output | First token ms | Decode tokens/s | Finish s | Wins |
|---:|---:|---:|---:|---:|---:|
| 7 | 32 → 64 | 265.6 → 263.8 | 31.36 → 33.65 | 2.270 → 2.145 | 8/8 |
| 7 | 256 → 64 | 1,265.7 → 1,274.4 | 25.98 → 28.10 | 3.693 → 3.520 | 8/8 |
| 15 | 32 → 64 | 259.7 → 271.8 | 30.17 → 33.66 | 2.342 → 2.153 | 8/8 |
| 15 | 256 → 64 | 1,237.9 → 1,316.9 | 25.72 → 28.24 | 3.701 → 3.546 | 7/8 |

First-token time can increase even as the last token arrives earlier. The verifier does most of its work after the first token. At 32 → 64 the median interval between token IDs is zero because several arrive together. The 95th percentile is still about 80 ms.

**Which core should transpose?** We tried [per-core panel selection](layouts-worker.md) for longer prompts. Both schedules [matched the reference](lossless-worker.md). At 512 → 8 the two schedules finished in 2.484 and 2.476 seconds, compared with 2.466 seconds using one diagonal layout on both kinds of cores. At 2,048 → 8 those medians were 9.944 and 9.992 seconds versus 9.912. The differences are smaller than the run-to-run ranges.

**Two output rows.** The activation correction for a four-byte dot depends only on the input. The [two-row AVX-VNNI loop](../../src/desktop/kquants.S) loads it once, then starts two independent dots with it. One version uses the biased FP32 representation below. The other converts exact signed integers on P-cores at widths of at least 4,096. This frees a register for one input load shared by both dots. With signed input codes in [−127, 127], the magnitude of the result is at most `4 × 128 × 127 = 65,024`, well inside the exact integer range of FP32. The eight accumulation chains still retain their original order.

The [biased](verification-twin1.md) and [integer](verification-twin2.md) variants each matched 47,677,440 scores. In [warm requests](layouts-twin.md) at 32 → 64, the single-row transpose took 2.207 s, versus 2.315 s and 2.309 s with two rows. At 256 → 64, those times were 3.628 s, 3.767 s and 3.742 s. Single-row won 21 of 24 pairs against the biased variant and 20 of 24 against integer. It remains the preferred implementation.

### Fitting wide inputs in L1

When the transposed Q8_0 inputs occupy at least 48 KiB, reading them again for each row can bring data back from L2. The [P-core experiment](../../src/desktop/dispatch.cpp) limits each pass to 27 KiB of inputs. Another 8 KiB holds the eight unreduced floating point lanes of each product for up to 32 rows and eight tokens. The next pass resumes those sums in the same order. The [AVX-VNNI kernels](../../src/desktop/kquants.S) reduce the eight lanes only after the last pass. The E-cores keep the original row traversal.

The [score check](verification-sliced.md) covered 286,064,640 values at three prompt lengths and six group widths. Every score matched. Against the existing transposed kernel, smaller inputs won 6 of 16 paired requests with [three guesses](layouts-sliced3.md) and 5 of 16 with [seven guesses](layouts-sliced7.md). For three guesses at 256 → 64, the median rose from 3.634 to 3.698 seconds. With seven guesses and the same sizes the medians were 4.430 and 4.401 seconds. The extra stores and reloads can offset the benefit of smaller passes. The latency preset leaves this option off.

### Sequential Q5 and Q8 rows

For a block of signed weights `w` and signed byte activations `x`, use `Σ wx = Σ (w+z)x − z Σ x` with `z=16` for Q5_0 or `128` for Q8_0. Each lane sums four consecutive products. Compute eight activation corrections once for the whole strip of rows. The correction starts at the FP32 bit pattern of 12,582,912 minus the signed offset. AVX-VNNI adds the integer dot directly to these bits. A four-byte signed dot stays within ±65,536. Around 12,582,912 the FP32 spacing is exactly one, so subtracting that constant recovers the signed integer exactly. The same update runs on every block, preserving the FP32 FMA order across blocks and the final eight-lane reduction.

This path reads contiguous GGUF rows and uses the same scales as the reference. An activation byte of −128 goes to the original code because its signed negation has special behavior. The optional lookahead prefetches two cache lines from the same strip. It reserves the final 1,664 bytes so a prefetch cannot reach another expert or worker's strip. Compare `--operators stream8 stream8+ahead` on Qwen4 or `--operators stream5 stream8 stream5+stream8+ahead` on Inkling.

## A mask from the grammar

The [structured row selector](../../src/desktop/structured.cpp) uses the actual grammar state to find legal IDs before scoring. A first-byte index only narrows the work for supported positive ASCII cases. The original grammar tests every candidate. Ambiguous states, unsupported sampling options and dense masks retain the full projection. The target computes the same logits on legal rows and places negative infinity elsewhere. The check mode compares against the complete mask and the [row test](../../tests/structured_rows.inc) checks sparse dot products and state reset. A valid schema says nothing about whether the answer is true.

### Checking one grammar per proposed position

For a proposed sequence of up to 15 IDs, each output column assumes that all proposals before it were accepted. The first column uses the real grammar. Each later column uses a private copy advanced by one more legal token. A rejected proposal ends the usable prefix. A final free-text value can use a dense column alongside the sparse ones.

The runtime checks the actual input IDs against the sampled token and all staged proposals before using these row lists. A different order, shorter batch or replay takes the full path. Some chat templates reserve control tokens in other grammar branches. Those IDs cannot be guessed, while a printable key in the current branch remains eligible. The [sampler tests](../../tests/grammar.inc) exercise both cases.

### Predicting indentation without changing the grammar

A JSON answer can deliver the newline, leading spaces and an opening quote in three consecutive tokens. Predicting the key without that prefix can reject the same otherwise correct guess three times. When the model emits a bare opening brace, the [literal drafter](../../src/desktop/structured.cpp) tries a line break and two additional spaces. A sibling copies the preceding indentation. An inline object stays inline. The drafter checks these characters against a copy of the live grammar and tokenizes the proposed run together, so a token can include a space and quote. It stops before choosing an unconstrained digit.

The last 64 generated IDs supply formatting hints. They come from the current sampler and are capped by the number already delivered in this request. A rollback therefore restores the hints with the sampler. The regular target check accepts or rejects each proposal. Corrections to a bad guess do not use any guesses past that position.

### Checking the highest scores first

A grammar can fix the next characters without fixing how the model tokenizes them. [Grammar-as-a-Drafter](https://arxiv.org/abs/2611.28349) explores proposing runs of tokens from the grammar. Our single-token shortcut instead uses the scores already produced for the current position. It can also check a position inside a speculative block.

The [AVX2 pass](../../src/desktop/kquants.S) takes a maximum for each of 32 disjoint sets of scores and finds the smallest maximum. A second pass keeps **every** score at least that high, including ties and any qualifying entries in the partial final vector. The lower limit for the cutoff is the lowest finite float, which excludes masked negative infinities. If the list overflows, the shortcut stops.

The [selector](../../src/desktop/legal.hpp) applies the live grammar to the list. If one legal ID wins outright, every omitted score is strictly smaller. An empty result, a tie for first place or an unsupported sampler falls back. The [tests](../../tests/legal.inc) cover incomplete vectors, masked rows, tied winners, overflow and a grammar that rejects the entire list. In check mode the normal sampler still runs, including any rejection pass, and must choose the same ID.

## Using recent target scores to propose tokens

The [multilingual probe](projection-recent.md) compares the retained scores with the full draft and reports time to completion for four prompt types.

Inspired by [NanoSpec](https://arxiv.org/abs/2605.26444), this version uses a rolling list for the **draft only**. By default the sampler has scored the full vocabulary. With bounded search it has only computed exact scores for the rows the bound could not exclude. The [selector](../../src/desktop/recent.hpp) treats the non-reserved scores as a matrix with 1,024 columns. One signed integer per column keeps 22 high score bits in monotonic order and a ten-bit row number. The entire set fits in 4 KiB. Up to 192 column winners at each of the last 16 steps are combined with the last 2,048 context tokens, the current anchor, a common prefix and the final 512 IDs.

For a screened target, a column may have no candidates. Qwen leaves skipped rows at negative infinity. Inkling applies `cap × tanh(score / cap)` after scoring, which maps negative infinity to `−cap`. The observer reads this cap from the target model and rejects the corresponding floor. If a real score shares the same truncated key as the floor, it checks the original score. A genuinely saturated low score may be lost from the draft list. This filter never removes a row from the target search. The four-column kernel shares a weight unpack between up to four **positions**, each with its own threshold.

The [three-way check](screen-recent.md) compared 149,235,188 bounds and 1,504,021 retained scores. The direct target, masked reference and screened run agreed on every output ID across four prompts per model. Only the two drafting runs must also agree on counts of proposed and accepted tokens. The fraction retained measures full row evaluations after the coarse pass. It does not measure total time saved.

The [residual sign check](screen-recent-sign.md) repeated that comparison with a second bound on the shortlisted rows. The checker verified 161,941,568 bounds against the full projection and compared 669,654 retained scores bit for bit. Both models reproduced every direct answer. Inkling's output graph maps discarded rows to the negative soft cap. Qwen passes through negative infinity, even though its unused soft-cap field defaults to 30. The history selector uses the graph's actual floor and the checker requires evidence that the draft saw it.

Q4_0 uses whole eight-row groups. Q6_K can refine a single row. The [draft head](../../src/desktop/projection.cpp) sorts and deduplicates the IDs, splits the work by the number of dot products and fills the gaps with negative infinity. The history is cleared at the start of each request. No candidate list is learned from other users or saved on disk. The approximation can miss a draft winner. The full target checks every proposal, so the cost of a poor list is extra work and fewer accepted tokens. The shadow test measures this separately from time to a complete answer.

In a [three-trial Qwen3.8 repeat](projection-recent-clean.md), a fixed list cut the median for 32 input and 64 output tokens from 7.733 to 7.065 seconds. On the Chinese prompt the model accepted just 57 of 378 fixed-list guesses across three trials and completion slowed from 8.065 to 12.378 seconds. Recent target scores brought that to 8.006 seconds, with 102 of 252 guesses accepted. The rank-256 projection took 13.349 seconds. All 36 shortened-head answers matched their full-head token IDs. This run measured one model at a time and did not run shadow checks while timing.

### One correction for eight draft rows

The Qwen4 prediction head uses Q4_0. Its CPU layout interleaves eight rows. For each group of 32 weights a signed four-bit value `w` is stored as a two's-complement nibble. Flipping the high bit of each nibble gives the unsigned value `u = w + 8`. All eight rows can share one correction computed from the activation `x`.

```text
Σ wᵢ xᵢ = Σ uᵢ xᵢ − 8 Σ xᵢ
```

The [assembly](../../src/desktop/kquants.S) flips both sign bits with one XOR per vector. AVX-VNNI handles the low and high nibbles separately, leaving the high ones shifted left four bits until after the integer dot. Every high product is divisible by 16. After shifting back, each half-row fits in a signed 16-bit lane because `16 × 15 × 128 = 30,720`. A word dot with ones combines the two halves and the correction inside the exact integer range of a float32 mantissa. Each resulting dot enters the same block-scale product and FMA sequence as before.

The worker prepares 40 bytes per 32 inputs once and can reuse them for many isolated vocabulary tiles. When any input byte is −128, the [dispatcher](../../src/desktop/dispatch.cpp) uses the original signed-byte routine. Negating that byte does not fit in an int8. The [native check](../../tests/q40.inc) compares both routes against the original CPU routine, including the output guards. In the [projection test](../../scripts/bench_projection.py), `--q40 --check` leaves the full head on the original implementation and compares the retained candidate scores with that independent result.

The [Qwen4 head comparison](projection-q40.md) checked 13,355,400 selected scores from two selection methods with zero bit differences. The recent list contained 422 of 445 original draft winners. In the timed comparison, both heads used the new assembly. The recent list took 1.890 s versus 2.176 s for the full head on code. All 12 corresponding target outputs had identical token IDs. That difference measures the effect of the candidate list.

The [six-round full-head comparison](layouts-draft-full.md) held the draft method fixed and changed only the Q4_0 kernel. Every pair agreed on proposed count, accepted count and all target IDs. At 32 → 128 and 512 → 128, the median paired reductions in total time were 0.97% and 1.24%. At 16 output tokens both paired medians favored the original routine by about 1%. These are small differences relative to the trial spread. The faster dot by itself is a small part of a full request.

In [six more rounds with recent candidates](layouts-draft-recent.md), Q4_0 assembly finished first in five of six 32 → 128 pairs and one of six 512 → 128 pairs. The 32 → 128 medians were 4.474 s and 4.423 s. The two 16-token cases split three wins each. The effect of the smaller vocabulary is larger than the difference between dot products on this machine. Both implementations remain available.

### Reusing the list inside a block predictor

Inkling 2 DSpark projects 2,304 features against 201,024 physical rows, then adds a 256-feature correction at each of the proposed positions. The correction depends on the preceding token and has only 200,058 rows. Both matrices use Q6_K. Their common logical IDs form one sorted list. The AVX2 page selector handles the final partial page. The base projection also scores the anchor. Workers mask the unused rows including physical padding and use the original quantized dot for each selected ID.

The check computes both complete products, verifies the identities and bit patterns of all retained rows independently, and passes the full scores onward. During timing the shortlist can change the prediction and every subsequent correction in a block. The target model still decides what reaches the user. This option assumes the bundled single-request, greedy CPU runner.

For four guesses, the anchor brings the base projection to five columns. `LLMCPU_DSPARK_PANEL=1` lets those five columns share the AVX-VNNI unpack of each retained weight row with `--draft dspark --draft-recent`. The kernel keeps five integer accumulators in parallel and carries five FP32 sums across the nine Q6_K blocks. The one-column Markov corrections still run sequentially. The separate `LLMCPU_Q6_FIVE=1` switch uses this kernel for eligible regular five-column products. Use `check-kquants --bench` to compare it with a four-column and a one-column dot.

With seven guesses the anchor brings the width to eight. Here the pinned CPU implementation switches to a tiled product. Using the single-column order gave 113,508 differing FP32 values in one 318,810-score test even though the delivered tokens agreed. The sparse routine now asks the complete kernel about tiling eligibility. In the tiled case it reduces each 256-weight block to one signed integer per input, converts the eight integers together, multiplies by the weight scale and then applies the activation scale. It uses the same fused or separate final multiply and add as the compiled reference. Even the largest possible block sum has magnitude at most `256 × 32 × 128 × 128 = 134,217,728`, within a signed 32-bit integer.

The [greedy transition check](latency-spark.md) measures another part of the draft graph. It compares every predecessor ID before timing the direct AVX2 maximum search.

## Selecting experts without sorting every score

For the two sparse models the router chooses eight experts out of 128 or 256. Arrange the scores in eight columns and take each column's maximum. Let `b` be the smallest of these maxima. At least eight distinct rows have scores at least `b`. No score strictly below `b` can belong to the top eight, even when the best scores are all in one column. The same argument applies with 16 columns for a ten-ID draft selection.

The [AVX2 selector](../../src/desktop/topk.cpp) collects the surviving IDs, then sorts only the first `k+1` places. A tie within the selected prefix or across its boundary, an unordered score or an overflowing candidate buffer sends the row back to the original algorithm. The draft backend preserves the pinned runtime's swap of its first two unordered results. [Tests](../../tests/topk.inc) compare both modes to their original graph operations. No expert is pruned by frequency or by the previous token.

## Extending a draft with repeated text

[SuffixDecoding](https://arxiv.org/abs/2411.04975), [SAM Decoding](https://arxiv.org/abs/2411.10666) and [CopySpec](https://arxiv.org/abs/2502.08923) exploit previously seen continuations. The [CPU experiment here](../../src/desktop/consensus.hpp) uses the current request only. It scans up to 64 prior occurrences of the latest token and compares at most 32 IDs backwards. AVX2 compares eight IDs per vector. A bit scan on the mismatch mask finds the end of the common suffix.

For a set of equally long matches, each step finds a candidate token by pairwise vote cancellation, then counts the actual supporters. Those still in contention must agree on **every token in the proposed prefix**. With four initial examples, three must support the entire string at every step. Two agreeing continuations among three survivors are insufficient. This avoids combining individually common columns into a sequence that no source contained. A single occurrence must match at least three tokens and receives a short budget.

Hybrid extension concatenates the last sampled token and the neural predictions onto a temporary search key. A prior occurrence must match at least four IDs including all proposed tokens and two committed IDs. The unverified tokens supply no votes. Extensions use at most eight additional IDs within both the remaining context and the lookup speculator's limit. A wrong neural prediction invalidates the rest of the block. Only the main model decides which tokens to emit.

## Continuing a numerical sequence

A repeated table can change in several columns at once. The [encoder](../../src/desktop/series.hpp) combines consecutive decimal tokens into integers up to six digits. Other tokens become negative integers by complementing their IDs. The [AVX2 test](../../src/desktop/kquants.S) examines four aligned periods, eight fields at a time. A negative value anywhere in a lane requires four identical IDs. Nonnegative values must have equal second differences. A constant table does not trigger the numerical proposer.

For the three most recent field values `b, c, d`, define `u = d − c` and `v = d − 2c + b`. The prediction `j` rows ahead is `d + j u + j(j+1) v / 2`. The triangular factor is integral, so the recurrence needs no float rounding. The encoder uses 64-bit arithmetic for this step. It preserves leading zeros and stops before an unsupported negative or seven-digit field. A grammar, a changed instruction or a model error can all break the pattern. The ordinary target checks every proposed ID and handles the first disagreement.

### Bounding an explicit range

In the [long continuation pilot](wide-pilot.md), an overlong guess resulted in a 315-position replay. The [range detector](../../src/desktop/range_forecast.hpp) looks for a stated start and end before a blank line and four rows of examples at the end. The literal segments must match. A column must advance by one in the requested direction and its next value must be the specified start. Conflicting lengths disable the shortcut.

For a matching request, the [AVX2 recurrence](../../src/desktop/kquants.S) advances eight columns in parallel. Each step adds the constant second difference to the first, then adds that first difference to the current row. An unsigned maximum detects negative or seven-digit values. The routine discards the entire forecast on any overflow of the permitted range. The [tests](../../tests/range_forecast.inc) compare the assembly with an independent 64-bit formula and cover descending rows, ambiguous requests, padding, changing text and interrupted progressions.

A record may span up to eight lines, including blank lines separating records. For example, each function in a sequence can have its own declaration, comment and indented return. The predictor tries periods in increasing order using the final 32 lines. It requires four matching record shapes and identical separators before running the same eight-column assembly. When refitting, the period must align with the start of the observed answer. This prevents ending the last function halfway through its body. The [tests](../../tests/range_forecast.inc) interrupt the output at every byte across all 36 combinations of record height and line spacing.

The complete candidate is tokenized with the target vocabulary. Its endpoint limits how far to speculate. It cannot end generation or override a model decision, including a requested exception that breaks the progression.

An explicit exception instruction such as “omit row 23” can mark a boundary inside the requested interval. A row count alone does not. The predictor stops its large block before that row. If the output departs from its guess, it can fit four new **completed** rows from the actual answer and resume within the original interval. A partial fifth line must already match the new prediction byte for byte. The planner retains the model’s real token IDs for the committed prefix. An explicit substitution can still supply an edit proposal when the range fit fails.

After the forecast ends, the ordinary suffix matcher still sees the earlier progression. It could immediately propose another 511 tokens across the requested change. The [fallback window](../../src/desktop/splice.hpp) now allows at most seven guesses for the first four positions at the endpoint, then 31 while searching for an alignment. Inside an unaligned forecast it also stops at the remaining length. A reliable alignment reopens the normal window. Unrelated prompts do not use this limit.

On [the revision task before this change](records-same.md) the target checked blocks of 32, 103, 512, 9, 21, 21 and 204 positions, counting the sampled token in each block. [With the limit](ranges-gap.md) it checked 32, 103, 8, 21, 21 and 204. Both accepted 383 proposals and emitted exactly the same token IDs. The counts of rejected proposals fell from 504 to zero. Median CPU time fell from 5.879 s in two rounds to 3.444 s in four. These are separate runs. On the [omitted station task](ranges-same.md) the same change saved 2.849 s but preserved a wrong answer. The squares control kept the same two batches and changed by under 3 ms. All three prompts and their complete output token hashes match across runs and devices.

## When to stop proposing tokens

[SpecDec++](https://arxiv.org/abs/2405.19715) treats the length as a sequential decision. [SMART](https://arxiv.org/abs/2604.09731) considers the cost of expanding a speculative tree. [Hybrid Spark](https://arxiv.org/abs/2611.05611) considers a choice between generated drafts and an existing sequence. [Cascade](https://arxiv.org/abs/2506.20675) weighs progress against verification cost on sparse models, where each extra position can send the verifier to different experts. This [desktop controller](../../src/desktop/draft_budget.hpp) uses a single path with up to seven Inkling guesses or fifteen Qwen guesses and no trained auxiliary classifier.

Let `pᵢ` estimate the chance that guess `i` agrees with the target given that all earlier guesses matched. Up to the remaining token budget, expected progress is `R(n) = 1 + Σⱼ₌₁ⁿ Πᵢ₌₁ʲ pᵢ`. The one is the token supplied by the target. For each longer length `j` we compare `R(j) C(n)` with `R(n) C(j)`. A four-input kernel can make the fourth position cheaper than the third, so the comparison includes every remaining length.

`C(n)` starts with desktop timing estimates for verifying an anchor with zero through seven guesses. It adds one draft step per MTP token or one DSpark block, then updates both costs with bounded moving averages. The current best logit's share among the ten leading draft scores provides a confidence signal. Eight bins update from target matches. The controller also learns match rates by position. After a rejection, later guesses never met the target on the committed history, so they contribute no samples. Each request clears the estimates.

These estimates influence how much to propose. A target verification pass decides what to emit. Compare direct, fixed, and cost-based windows on the same prompts. Timing can affect draft length, so the reports retain complete output hashes and acceptance counts.

### Returning to drafting after a loss

The [time controller](../../src/desktop/draft.hpp) times two direct steps, then measures each attempted draft in units of one direct step. An attempt that takes 3.2 steps and commits two positions loses 1.2 steps. The controller carries 80% of the previous balance into the next update, caps each change and discounts unusually long samples. With `--draft-margin`, one lost step or a half step after at least two attempts triggers a pause. Successive pauses grow from eight to 64 direct steps.

The AVX2 scan retains the two largest observed scores of the last committed position. Three consecutive gaps of at least two logit units can end a pause early. The rule never authorizes an output. It can overestimate confidence when a screen omits the true second choice. The [Inkling comparison](latency-margin-inkling2.md) includes ordinary, timed and margin-based scheduling. The margin helped with the longer ordinary prompt. The speedup on code came mainly from proposing blocks in the first place. All 60 CPU runs with drafts matched the direct CPU token IDs.

On [Qwen4](latency-margin-qwen4.md), adding the margin to the packed, fitted 15-guess method reduced median first-token time for 32 → 64 from 321 to 271 ms. The final token arrived later, at 2.382 instead of 2.239 seconds. The change also reduced the median for 256 → 64 by 88 ms, within the variation of these three trials. The 48 CPU token comparisons all passed. These timing results do not justify enabling pauses on every request.

With a 511-token text predictor available before the neural head, the pattern changed. In the [three-trial Inkling run](latency-pause-inkling2.md), timing backoff reduced 32 → 64 from 3.928 to 3.673 seconds. The margin version took 3.797 and direct packed generation took 3.172. On the variable rename the margin version cut the direct 7.096 seconds to 3.363. The [equivalent Qwen4 run](latency-pause-qwen4.md) favored uninterrupted drafting over margin backoff on all five cases. For example it finished 32 → 64 in 2.128 versus 2.175 seconds. All 75 CPU draft outputs matched the packed direct controls. Reported acceptance divides accepted guesses by all guesses offered. The untested suffix after a rejection is counted in work offered, but is excluded from confidence updates.

### Pausing a block predictor

`--draft-odds` lets Inkling try its first block immediately. For an observed prefix of `k` correct guesses, update a running score by `S ← 0.75 S + k − r log₂(3)`, clipped to [−4, 3]. Here `r` equals one only when the verifier reached a wrong guess. These increments compare two illustrative conditional match rates, 80% and 40%. Each match doubles their likelihood ratio and the first rejection divides it by three. Forgetting and clipping make this a scheduling heuristic. Untested guesses never enter the score.

Measure the whole attempt in direct target steps, including the time to draft, check and recover. Subtract `1 + k` for the output we obtained, clip the loss to [−2, 2] and add it to 75% of the previous balance. The balance stays in [−1, 4]. A discarded block adds its cost and supplies a direct timing sample. It supplies no evidence about match rates. Before the first direct sample, the controller uses the request's current estimate of the one-token verification cost.

Pause when the balance exceeds 0.3 steps with a score at most −1.25, reaches one step with a negative score or reaches 2.5 steps by itself. Successive pauses last 16, 32, 64 and then 128 eligible neural calls. A gain of more than 0.4 steps with at least two accepted guesses resets the next pause to 16. A text match can still run during a pause. The [controller](../../src/desktop/draft.hpp) clears both values, the pause and the direct timing samples between requests. The target retains its usual greedy acceptance rule.

For independent controls, add `--draft-lookup-min 16` to a hybrid request. By default a plain match needs to offer at least one more token than the neural cap. Requiring 16 instead can avoid verifying a long continuation inferred from just a few common words. It can also suppress useful short copies. The numerical and explicit edit predictors run before this check.

### Measuring the cost on an actual continuation

For a group of width `w`, the anchor token is guaranteed. Let `p` be the conditional probability that each next guess is correct given that all earlier ones were correct. The expected number of committed positions is `1 + p + … + p^(w−1)`. The [research on expert bytes and bandwidth](https://arxiv.org/abs/2610.34440) motivates separating weight reuse from measured time. We solve for the smallest `p` that pays for either the extra logical bytes or the extra target graph time. The latter also includes matrix arithmetic and synchronization.

The [matched replay](replay-windows.md) fed the actual generated token IDs back into each model in nonoverlapping groups. The checker compared 401,298,048 output scores with their sequential reference, including a repeated width-one pass. Every bit matched. On Qwen4 at width eight, the byte model predicts a threshold of 34.2%. Measured time raises it to 57.8%. On Inkling 2 the thresholds were 62.7% and 72.0%. On Qwen3.8 they were 0% and 31.5%. Drafting, rejected paths and rollback can raise the cost further. Exact agreement here covers teacher-forced positions in one 64-step continuation per model.

### Longer MTP predictions

The Qwen heads can now offer up to 15 guesses. The default cost window still ends at seven. With `--draft-budget --draft-tokens 15`, the planner estimates longer verification times from the [eight- and sixteen-position costs](verification-pools.md) and scales them as the request runs. Further positions have little history, so their prior for the chance of a match is `0.55 + 0.36p`, where `p` is the current probability of matching the whole prefix. This is a scheduling heuristic. The target still evaluates the complete proposed window and stops accepting at the first disagreement.

Use `scripts/bench_desktop.py qwen4 qwen38 --engines cpu-budget cpu-budget-long cpu-budget-recent cpu-budget-long-recent cpu-fifteen cuda --inputs 32 --outputs 64 --copy --code --trials 3` to compare the two budgets with a fixed maximum of 15 and the same models on CUDA.

### Choosing how much of a Qwen draft to verify

A head can confidently propose two IDs and then become uncertain. At that point it has already paid for all three guesses. Checking the third still requires a larger target graph and may touch more experts. [EcoSpec](https://arxiv.org/abs/2607.12696) motivates accounting for the verification cost of extra expert routes. Here we use the measured shape of the cost curve and the current request's timing. The [sparse MoE study](https://arxiv.org/abs/2610.38981) also found that expert overlap across positions changes the cost of verification. [EVICT](https://arxiv.org/abs/2605.00342) prunes a draft tree using predicted benefit and profiled cost. This implementation compares prefixes of a single sequence and needs no prediction of specific expert IDs.

With `--draft-trim`, after `n` guesses the planner compares every allowed prefix `k ≤ n`. The score is `R(k) / (D + s V(k))`. The measured draft time `D` is identical for every choice. The target cost `V(k)` includes the anchor, and `s` adjusts it to observed times in this request. A shorter prefix wins a tie. While deciding whether to generate another guess, the planner first estimates `D` from the number of guesses already made. It then compares possible longer drafts with the best current prefix.

The server drops speculative key and value rows before it runs the target. Only the retained guesses enter verification. The draft cost is divided by the number generated, including discarded guesses. The verification cost is updated using the number offered. No rejected or discarded suffix is labelled as if it had been tested. Dropping the entire draft still produces an ordinary target token.

The [native test](../../tests/kquants.cpp) compares decisions against 16,384 exhaustive searches over both models, varying confidence, time already paid, target cost, maximum length and minimum length. This verifies the arithmetic. The estimates still have to earn their cost on live requests.

The [Qwen4 comparison](latency-trim.md#qwen4) used three requests per case, with fresh prompt processing every time. All 60 draft completions matched the direct CPU token IDs. At 32 → 64, recent candidates plus the 15-token trim policy finished in 2.264 s versus 3.294 s direct and 2.307 s with the same budget and no trimming. For copying, the corresponding times were 1.215, 2.712 and 1.254 s. For code, keeping the full budgeted prefix was faster at 2.292 s versus 2.329 s. The incremental effect of trimming was small relative to the gain from verified drafting itself.

In the 15-token trim process the server shortened 94 of 263 windows, including 15 emptied windows. It sent 716 of 810 guessed tokens on to verification. These trace counts include the startup chat and may precede an output-length cap. The table uses only the timed requests and counts the proposals actually offered.

The [dense Qwen3.8 27B run](latency-trim.md#qwen38) also matched the direct CPU output IDs on all 60 draft requests. At 32 → 64, the longer budget without trimming improved generation from 4.88 to 11.05 tokens/s and cut the median total from 13.731 to 6.335 s. First token stayed near 650 ms. On code the longer trimmed draft cut 19.942 to 8.042 s. Copying matched all 132 guesses it offered in three runs and cut 11.128 to 3.086 s. The 4090 finished that same copy in 0.973 s. Its output agreed with the CPU there and diverged on the other three cases. The longer drafts deliver bursts, with a median inter-token gap near zero but a 95th percentile of 500 ms on the trimmed copy case.

### Choosing after a complete block

Inkling 2 produces one block of up to seven guesses in a single DSpark call. Every score is already available when the first guess is examined. The `--draft-block` policy reads the confidence for each position, applies the request-local calibration and compares the expected progress per microsecond for every eligible prefix. The target verification cost varies with the prefix length. Every option pays the same block generation cost, including the choice to discard the entire block and compute just one target token. Ties go to the shorter prefix. The first untested token and its successors contribute no training observations.

[LibraSpec](https://arxiv.org/abs/2608.08721) studies how much of an already generated block to verify. [CoRe-Draft](https://arxiv.org/abs/2612.06332) studies expected reward per verification cost across requests. This experiment applies the cost comparison to a single local request with a small enough block to enumerate directly. The native test independently scores 8,192 confidence sequences by division and checks the integer length chosen with cross products.

In the [three-trial comparison](latency-block.md) the adaptive block predictor with recent candidates cut the 96-token code completion from 5.427 s to 3.123 s. Its 95th percentile gap rose from 59 to 190 ms as the answer arrived in bursts. The 48-token copy finished in 2.182 s instead of 3.424 s. All 117 proposed copy tokens over the three trials were accepted. On 64 tokens of ordinary generation it took 4.173 s compared with 3.833 s for direct CPU. The CPU variants matched the control's token IDs. CUDA finished sooner on all three tests.

To reproduce this comparison, run `scripts/bench_desktop.py inkling2 --engines cpu cpu-auto cpu-budget cpu-block cpu-block-adaptive cpu-recent cpu-budget-recent cpu-block-recent cpu-block-recent-adaptive cuda --inputs 32 --outputs 64 --copy --code --trials 3`. The two adaptive variants also measure the time lost to rejected guesses to decide when to pause drafting.
