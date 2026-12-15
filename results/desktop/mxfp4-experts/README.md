# AVX-512 MXFP4 expert products with the original row reductions

On four synthetic GPT-OSS-shaped experts, a two-stream AVX-512 kernel ran **1.343× as fast with one shared input and 1.346× as fast with four distinct inputs** as the mapped CPU path. Both comparisons won all 24 confirmation rounds while cycling through 134.47 MiB of weights per layout. Each timed graph matched the mapped row reference bit for bit.

These are warm, single-token expert graph measurements. The [full-model GPT-OSS results](../mxfp4.md) use the existing runtime. This standalone experiment measures no model load, prompt processing, generated tokens, SSD throughput or GPU performance. It changes no runtime defaults.

## What the comparisons show

The [full tables](timings.md) include absolute timings, both controls and both working set sizes. Each run has its own mapped baseline. The one-stream and two-stream kernels ran in separate processes at different times. Their timings do not establish a paired comparison against one another.

| Run | Rounds × repetitions per arm | Rotating, one shared input | Rotating, four inputs | Estimated 2:1 cost ratio |
|---|---:|---:|---:|---:|
| [One stream](raw/single/summary.txt) | 12 × 24 | 1.0982× (11/12) | 1.0911× (11/12) | 1.0974× (11/12) |
| [Two streams](raw/dual/summary.txt) | 12 × 24 | 1.3142× (11/12) | 1.3029× (11/12) | 1.3160× (12/12) |
| [Two streams, same binary again](raw/confirm/summary.txt) | 24 × 48 | 1.3430× (24/24) | 1.3459× (24/24) | 1.3373× (24/24) |
| [Two streams, rebuilt confirmation](rebuild/timings.md) | 24 × 48 | 1.2475× (24/24) | 1.2157× (23/24) | 1.2039× (24/24) |

For each arm and round, we take the median elapsed time per graph. Each ratio above is the median of the per-round mapped time divided by the candidate time. Parentheses count strictly faster candidate rounds. A gate and an up projection each share an input across experts. A down projection uses one input per expert. The last column first adds twice the one-input time and the four-input time within each arm, then compares those sums. This estimate leaves the projections independent. The actual model additionally has to route inputs, compute activations, run attention and score the vocabulary.

The single-stream estimate fell from **1.3904×** on a single bank to **1.0974×** on the rotating test. In the two-stream confirmation the corresponding figures were **1.4390×** and **1.3373×**. The [rotating confirmation](raw/confirm/banks8.jsonl) favored the candidate both when the mapped arm ran earlier in the round and when it ran later. Each round measured all three arms using the same worker pool. The order cycled through all six permutations.

The [rebuild](rebuild/timings.md) reran the entire protocol with the published shell script. Both rebuilt checkers and both benchmarks matched the original executable hashes. The rotating confirmation retained a gain in both orders, with a smaller margin. The weighted estimate was 1.2151× when the mapped control ran first and 1.1971× when the candidate ran first. These are separate measurements on a shared virtual machine. The counts below describe one execution of the protocol.

## Why use the mapped reference?

In an [earlier model profile](../avx512/profiles/gpt-oss-20b-mapped.json), routed MXFP4 operations accounted for 1,738,489 of 3,520,602 microseconds across 32 decode graphs. In an [independent model comparison](../mxfp4.md#independent-layout-check), switching between the ordinary mapped and repacked upstream paths changed the highest-scoring token at 61 of 456 fixed positions. Preserving the original four-bit codes alone cannot ensure identical rounding.

The [STBLarge technical report, sections 2.2 and 2.3](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf) discusses retaining experts in a form that decodes to the original bits. This CPU experiment uses llmcpu's existing eight-row storage and checks the arithmetic separately. It neither compresses the weights further nor predicts which experts to run.

The [benchmark](src/bench.cpp) compares three arms.

| Arm | Storage | Computation | Required reference |
|---|---|---|---|
| Mapped | Original row order | Existing [row kernel](../../../src/desktop/mxrows_512.inc) | Original x86 AVX2 row dot |
| Packed | CPU_REPACK, eight rows | Existing [packed kernel](../../../src/desktop/mxfp4_512.inc) | Stock packed routine |
| Candidate | Same buffer and graph as packed | [One stream](src/mapped8.S) or [two streams](src/dual/dual.S) | Original x86 AVX2 row dot |

“Mapped” names the arithmetic and layout. The synthetic weights reside in allocated memory. The mapped and packed graphs also use their respective worker schedules. The measured difference includes those schedules. The packed control has its own arithmetic and provides timing context only. On the eight-bank reference sweeps it differed from the mapped result at 79,555 of 92,160 rows with one input and 79,689 with four.

## How the kernel preserves the reduction

Each 136-byte block contains eight exponent bytes, eight rows of eight packed code bytes and the remaining eight bytes of each row. The [existing packer](../../../src/desktop/dispatch.cpp) preserves the original 17-byte payload per row. The two-stream variant traverses two disjoint halves of the row tiles at once, broadcasting each activation and correction to both. A remaining complete tile uses the single-stream function.

1. The [activation panel](../../../src/desktop/mxrows_512.inc) stores the Q8_0 bytes, FP32 scales and a negative correction for each group of four products. For doubled E2M1 values `w` and signed activation codes `x`, the unsigned-by-signed VNNI operation evaluates `sum((w + 12) * x) - 12 * sum(x)`. This gives the original signed integer dot within each four-product group.
2. Each lane carries one such group for one row. The half E8M0 scale has FP32 bits `0x00200000` for exponent zero, `0x00400000` for one, and `(e - 1) << 23` otherwise. Multiply by the activation scale, then accumulate the converted group dot with a fused multiply-add. The eight groups per row stay separate, each with even and odd block chains.
3. Add the corresponding even and odd chains first. Then merge groups at distances four, two and one. This matches the [b13171 x86 AVX2 reduction](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cpu/arch/x86/quants.c#L1000-L1045).
4. The [wrapper](src/candidate.hpp) uses the original mapped dot on restored rows for signed −128, nonfinite activation scales, odd block counts, incomplete row tiles and disabled dispatch. Invalid spans fail before output writes. A valid partial tile needs a padded eight-row allocation.

## Native checks and evidence limits

The [native checker](src/check.cpp) tests raw byte reconstruction and compares each FP32 output to an independent row dot. It exercises protected page boundaries, offset weights, disabled paths, signed extremes, all 256 exponents and four settings for flushing subnormals and treating denormal inputs as zero. Each [enabled run](raw/confirm/LLMCPU_AVX512=512.log) passed 2,524 cases including 564 all-vector and 420 mixed cases. Four software controls forced all 2,524 cases through the reference path. These controls ran on the same CPU.

Each graph selects four 2,880 × 2,880 matrices in a fixed permuted order. The one-bank case reuses 16.81 MiB per layout. The other cycles through eight banks. Both use seeded synthetic inputs. The benchmark verifies dispatch coverage in a preflight sweep and performs a second sweep to warm the graphs. Every call compares all 11,520 output floats using `memcmp` after stopping its timer. A mismatched output or unexpected candidate fallback aborts the trial.

The six bank tests retain 20,736 timings across all three arms. The candidate accounted for 79,626,240 checked FP32 outputs in timed calls and 99,532,800 including preflight and warmup. Counts include repeated inputs. The files preserve timings, dispatch and comparison counts, and the number of differing control rows. Only a live rerun can repeat the checks on the tensor bytes.

## Verify offline

From this directory use Python 3.11 or later. No model, compiled program or third-party library is needed.

```sh
python3 -BS verify.py
python3 -BS test_verify.py
```

The [verifier](verify.py) checks the [source and data hashes](SHA256SUMS), native logs, reference selection, complete permutations, row counts, timing arrays, summaries and [tables](timings.md). The original [one-stream](src/proof.sha256) and [two-stream](src/dual/proof.sha256) build records retain hashes for their sources and executables. Executables are excluded.

## Reproduce the native experiment

The recorded trials ran on an AMD EPYC 9V74 Linux VM with five guest CPUs, a four-CPU quota and 16 GiB of memory. The Linux build used GCC 14.2 and llama.cpp b13171. Use an x86-64-v3 host with AVX-512 F, BW, DQ, VL and VNNI, GNU binutils, Bash and `taskset`. The benchmark requires logical CPUs 0, 2 and 4 and pins three workers. Keep other CPU work quiet.

From the repository root build the [Linux CPU runtime](../../../DESKTOP.md#linux-x86-64) first, then give the runner a fresh directory. The experiment links the three existing GGML static archives into synthetic programs only. No model weights are required.

```sh
bash scripts/build_desktop.sh
study=results/desktop/mxfp4-experts
bash "$study/run.sh" build/mxfp4-graph-trial
python3 -BS "$study/verify.py" --rerun build/mxfp4-graph-trial
```

The [runner](run.sh) builds both kernels, runs the five checker configurations before each series and saves all measurements under the chosen directory. The confirmation reuses the two-stream binary. The new `timings.md` uses the local measurements. Compiler versions and build paths can affect executable hashes. The native timing results apply to the tested synthetic graphs and CPU only.
