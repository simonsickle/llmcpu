# GPT-OSS 20B on a three-worker CPU

The [ggml-org GPT-OSS 20B GGUF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/tree/41e8a94d15d62070b36cf4553a0250717ecf46b8) is 11.28 GiB. The experts use MXFP4 and the attention and output matrices use Q8_0. There are 32 experts per layer and the model selects four. The kernels keep every selected expert and the original four-bit weights.

The [MXFP4 scale study](mxfp4-scales/README.md) tests whether one 16-entry register table could serve four weight rows together. Exponents 116–131 covered all 360 scales in 2,297 of 2,304 sampled tiles across all 32 experts and 24 layers. Seven tiles needed a fallback. A separate full-file SHA-256 check matched the pinned model, and both sampling runs reproduced byte for byte.

The [AVX-512 register lookup](mxfp4-scales/kernel/README.md) matched all 2,851,200 synthetic scores and lost all 12 timing pairs in both memory layouts. It ran at 0.840× the original rate for repeated reads and 0.870× for streamed weights. The existing lookup stays in use.

The [compact activation experiment](mxfp4-panel/compact/README.md) moved integer corrections from each input to the shared weight rows. This cut the eight-input working panel from 48,960 to 25,920 bytes. In [336 single-worker timing pairs](mxfp4-panel/compact/summary.md), the smaller panel lost throughput on every repeated-weight setting. Five inputs with 512 streamed matrices gained 6.7% and won 11 of 12 pairs, but the eight-input follow-up ranged from 0.933× to 0.996× across eight settings. The runtime keeps the original panel. These are synthetic strips with GPT-OSS dimensions.

The [sixteen-input experiment](mxfp4-panel/triple/README.md) shared three decoded weight rows between two panels. It won 45 of 48 pairs with repeated weights and inputs, then 22 of 48 with [distinct weights and inputs](mxfp4-panel/triple/summary.md). The runtime keeps the original kernel for assignments that short.

With [32 to 128 different inputs per strip](mxfp4-panel/triple/groups/README.md), the same prototype won 136 of 144 pairs at a geometric mean of 1.193×. These [synthetic timings](mxfp4-panel/triple/groups/summary.md) include the cost of preparing each group. At sixteen inputs it still lost most pairs.

The [two-token replay](mxfp4-tickets/routes/README.md) checks whether grouping preserves the same greedy answers. Ordinary grouping changed two next-token choices over a fixed 64-token history in both b13171 and the optimized build. Ordered verification reproduced every singleton score and expert count. The [row scheduling study](mxfp4-tickets/README.md) uses those expert choices to test how three CPU workers divide an MXFP4 projection.

The [full-model replay](mxfp4-tickets/model/README.md) uses the known input history and checks the prompt and all 64 continuation vectors independently. Each worker selected the new schedule only for ordered verification pairs, leaving prompt dispatch intact. All four schedules reproduced the single-token scores. The inputs in this replay are supplied in advance, so it measures no proposal acceptance rate.

In [six additional controls](mxfp4-tickets/orders/README.md), selecting the ordered FP32 path alone restored every singleton score on this history. The GGUF's only FP32 matrix weights are its 24 routers. The general verification setting still preserves all four operation families.

Across the eight observed expert pairs, the [projection graph](mxfp4-tickets/findings.md) favored 480 rows over the default in 44 of 48 rounds at a median 1.208×. Against 64 rows on the same global queue, it won 35 of 48 at 1.077×. These figures pool the six round ratios per observed case in the [comparison table](mxfp4-tickets/comparisons.csv). The graphs use synthetic weights and activations.

The ordered full-model replay's largest tested task size, 480 rows, won 5 of 8 paired rounds at 1.049×. Its median absolute deviation was 0.087, larger than the measured advantage. The [live request study](mxfp4-tickets/requests/README.md) checks how these schedules interact with actual proposals and rejections. The default stays unchanged.

A [separate one-token replay](mxfp4-tickets/single/README.md) used the same 64-token history with ordinary single-token steps. Grouping 480 rows cut the number of work items from 829,440 to 110,592. It matched all 12,869,632 continuation scores per pass. The 1.030× median ratio across eight pairs fell to 0.965× when the candidate went first.

The [bounded expert cache experiment](mxfp4-hot/README.md) tests keeping a second, interleaved copy of frequently used weights. It builds on the slot idea in STBLarge. The favorable synthetic workload kept two of four expert IDs fixed. Simulating the same two-slot policy on the 64-token GPT-OSS history gave only 15.44% reuse. The linked study separates measured graph timings from this estimate.

On the [16-position GPT-OSS check](mxfp4-hot/tables.md#gpt-oss-20b-checks), the actual cache built 132 matrices and reused them on 264 of 4,620 matrix visits (5.71%). The full 3,217,408 FP32 scores matched upstream and ordinary mapped execution. This short run measures reuse and numerical agreement.

For repeated questions about one document, [the original 512-cell sliding-window store](batching/prefix-blocks/gpt-oss/ring/README.md) preserved the fresh scores when two requests reused a 768-token prefix after short rewinds. [Rewinding 257 positions](batching/prefix-blocks/gpt-oss/ring/summary.md) crossed the ring boundary and changed all eight later score digests. [Increasing storage](batching/prefix-blocks/gpt-oss/pilot/README.md) by 36 MiB changed all 12 full score digests on the long directory, even when recomputing every prompt. The generated IDs and text still agreed.

### Sharing decoded weights across sixteen prompt positions

In the [full-model comparison](mxfp4-panel/triple/prompt/README.md), each GPT-OSS expert still used the weights from the original GGUF. The candidate shared three rows of decoded weights between two groups of eight inputs when at least 32 positions went to that expert. Both configurations matched [every vocabulary score](mxfp4-panel/triple/prompt/summary.md) in the automatic and AVX2 checks. Only the AVX-512 configuration used the new kernel. Its first successful call occurred during the 128-token request.

Two servers stayed open on the same Linux VM. They took turns handling one uncached prompt at a time with three workers. Each answer used eight greedy tokens. The six pairs at each length split evenly by order. The arrows compare the original eight-input kernel with the new setting. Ratios above one favor the new setting. First token includes processing the prompt. The whole request also includes the remaining seven tokens and stream closure.

| Prompt tokens | Prompt tokens/s | Paired prompt ratio | Prompt wins | First token | Whole request ratio | Whole wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 19.69 → 20.42 | 1.091× | 3/6 | 6.50 → 6.28 s | 1.107× | 4/6 |
| 767 | 26.82 → 29.63 | 1.147× | 5/6 | 28.60 → 25.89 s | 1.117× | 5/6 |

The [Linux memory samples](mxfp4-panel/triple/memory.json) bracket the [timing run](mxfp4-panel/triple/prompt/raw/mx205-time.json.gz). Of the 16 GiB limit, shared memory including temporary build files accounted for 6.94 GiB before the run and 6.94 GiB afterward. That left at most 9.06 GiB before launch for both processes, filesystem cache and all other users of this limit. The 11.28 GiB model could not stay entirely in memory. Neither sample measures peak process usage or a specific disk's throughput. File reads can obscure differences between the two kernels.

#### Three repeats with more file cache

The [first repeat](mxfp4-panel/triple/prompt/resident/summary.md) freed space by compressing temporary build files. The [second repeat](mxfp4-panel/triple/prompt/resident/repeat/summary.md) moved that archive out of shared memory. A [third repeat](mxfp4-panel/triple/prompt/resident/mapping/README.md) kept a read-only view of the model open in the driver. Every run used the same binary and verified the same requests and answers. All three repeats started with every page present. Each subsequently lost some pages and recorded major faults. The [initial file check](mxfp4-panel/triple/prompt/resident/load/README.md) and a later attempt with one page missing stopped before launching either server.

Across the [24 timing pairs per prompt length](mxfp4-panel/triple/prompt/resident/mapping/summary.md#paired-results-across-four-runs), the 767-token prompt ran faster in **22 pairs**, with a median paired speed ratio of **1.124×**. Complete requests finished sooner in 20 pairs at 1.118×. The individual prompt ratios ranged from 1.080× to 1.151× across the four runs. At 128 tokens, prompt processing won 15 of 24 pairs at 1.061×, with a slowdown in the first repeat. The interval after the first token favored the candidate in only 8 of 24 short-prompt pairs and 11 of 24 long-prompt pairs. The new kernel only applies to grouped prompt positions. The results support [trying it on long prompts](../../DESKTOP.md#sharing-expert-weights-across-prompt-positions). They give no evidence of faster single-token generation.

The [Windows x64 adapter tests](mxfp4-panel/triple/prompt/windows/README.md) exercised the three new assembly functions on Linux, including the signed-byte fallback and forced AVX2 controls. Native Windows timing remains open.

## Original GGUF layout

With `--weights mapped` the runtime reads the tensors directly from the file. The [raw timing samples and score hashes](avx512/gpt-oss-20b-strips.json) cover four rotations on Linux with three workers pinned to logical CPUs 0, 2 and 4 on an AMD EPYC 9V74 VM. The VM exposes five logical CPUs, a four-CPU quota and 16 GiB of memory. The host supports AVX-512 VNNI and lacks AVX-VNNI. All builds use [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/tree/88405c1afe4557e6e90e078650d94d61a3a568aa).

| CPU implementation | Prompt tokens/s | Generated tokens/s |
|---|---:|---:|
| Stock AVX2 in the same build | 15.41 | 7.63 |
| 256-bit VNNI, original MXFP4 kernels | 16.19 | 7.52 |
| **512-bit VNNI, MXFP4 and Q8_0** | **44.28** | **10.46** |
| Upstream native build, timing only | 16.45 | 7.85 |

Each invocation warmed up both workloads and measured two repetitions of a 128-token prompt and a separate 32-token generation. Rates are medians of the per-round median rates. Comparing within each round, the median speedups over the stock AVX2 control were **2.92× for prompts and 1.34× for generation**. Against native llama.cpp they were **2.66× and 1.30×**. AVX-512 won all four rounds against every control on both workloads.

Before timing, the unmodified AVX2 reference, stock, 256-bit and 512-bit modes processed the same nine input chunks at 456 positions. The input IDs, top choices and all **91,696,128 FP32 scores matched bit for bit**. The pinned model SHA-256 is `27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901`. The score SHA-256 is `64d064938733a3c8452177aaab26fbe30e44c47bd6330bb1d6ccef204fcc56c9`.

The timing workload uses synthetic token IDs, excludes startup, and runs entirely on CPU. Native llama.cpp was compiled separately with `GGML_NATIVE=ON`. Its numerical output is outside the parity comparison. This run provides no GPU measurement.

## Assigning mapped rows to workers

The [mapped scheduler](../../src/desktop/raw_tasks.inc) now gives each worker 128 output rows at a time on batches of at least 32 tokens. Each worker can share the unpacked weights across the full list of inputs routed to that expert. Assigning more rows at once also reduces repeated activation preparation. A very short final piece joins the previous strip. Expert selection, numerical reductions and the order of output rows stay the same.

In the [64-token prompt sweep](avx512/mxfp4-strip-sweep.json), all three alternatives beat the original schedule in all four rounds. Each invocation measured one prompt and a separate 16-token generation. The widest tested strip gave the highest median throughput. The 96-row and 128-row configurations had similar paired gains.

| Requested rows | Prompt tokens/s | Paired prompt speedup | Generated tokens/s |
|---|---:|---:|---:|
| Original | 39.72 | 1.000× | 12.29 |
| 64 | 45.34 | 1.197× | 12.04 |
| 96 | 47.52 | 1.253× | 12.75 |
| 128 | 48.06 | 1.245× | 12.30 |

Forcing the same strip sizes on single-token generation gave mixed results. A [second sweep](avx512/mxfp4-decode-sweep.json) tested 240, 480 and 960 rows with 32 generated tokens and two repetitions. Median paired speedups were 1.093×, 1.124× and 1.113×. Every setting lost at least one of four rounds. Small batches retain the original scheduling.

The [initial implementation](avx512/gpt-oss-20b-mapped.json) reached 38.55 prompt and 10.48 generated tokens/s with a 128-token prompt. It used ggml scheduling at every batch length. The two full benchmarks ran at different times on the shared host. Use the within-round sweep above to isolate the effect of scheduling.

### Why single-token work still uses a queue

A separate experiment split the four selected experts into three fixed ranges, one per worker. Each worker took 3,840 output rows and converted each of its input vectors once. This removes the work queue but makes the whole graph wait for its slowest range.

The [2,000 graph timings](avx512/mxfp4-fixed.tsv) used four synthetic 2,880 × 2,880 expert matrices, 16.81 MiB in total, with three persistent workers on CPUs 0, 2 and 4. One shared vector represents the gate or up projection. Four separate vectors represent the down projection. Each case alternated schedules over 10 pairs with 25 timed repetitions per launch. The graph matched its layout's stock reference before and after timing. Each row below compares the two within-launch medians across those pairs.

| Layout | Input vectors | Original ms | Fixed ms | Paired speedup | Fixed wins |
|---|---:|---:|---:|---:|---:|
| Mapped row order | 1 | 0.513 | 0.634 | 0.819× | 4/10 |
| Mapped row order | 4 | 0.515 | 0.638 | 0.818× | 2/10 |
| Repacked | 1 | 0.416 | 0.424 | 0.982× | 2/10 |
| Repacked | 4 | 0.420 | 0.411 | 1.020× | 7/10 |

The fixed split regressed both row-major cases and had little effect on packed latency. We left it out of the runtime. These are hot graph timings. A full model streams many more weights.

### Reusing the same input across work items

The [activation reuse experiment](mxfp4-panel/README.md) prepares each input once per worker and expert. In a three-worker projection this took 12 preparations instead of 180. The synthetic comparison split 50 wins and 46 losses, with a median paired ratio of 0.998×. Every checked score matched the original GGUF path across 456 prompt positions and 16 single-token steps. The regular build keeps the original queue and preparation policy.

### Unpacking two MXFP4 blocks with AVX-512 VBMI

An [experimental byte-permutation kernel](mxfp4-vbmi/README.md) reads each pair of 17-byte blocks in one masked load, without a second copy of the expert matrix. It matched all 91,696,128 scores in the full GPT-OSS check. The original AVX-512 VNNI kernel was faster on median in all nine synthetic configurations, covering one or two inputs and every degree of expert overlap. The VBMI patch remains separate from the build.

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

A [synthetic expert graph study](mxfp4-experts/README.md) tested eight-row storage with the original mapped reduction. In a 24-round confirmation with rotating weights, the two-stream AVX-512 kernel ran 1.343× as fast with one shared input and 1.346× as fast with four distinct inputs as the mapped graph. Every output matched the mapped row reference. These graph measurements exclude weight packing and the rest of the model. The experiment leaves the runtime unchanged.

The [full GPT-OSS 20B experiment](mxfp4-mapped/README.md) kept the mapped reduction when using eight-row expert storage. This restored all 91,696,128 reference scores across 456 positions, including the 61 top choices that ordinary repacking changed. For the 32-input, 32-output test, the warm request ratio was 0.992× and the first reply took longer in all four pairs. Peak resident memory increased from 9.9 to 13.2 GiB. We kept ordinary mapping as the recommendation for this machine. The [experimental patch and graph checks](mxfp4-mapped/graphs/README.md) are available for reproduction.

With [128 input tokens and 32 outputs](mxfp4-mapped/README.md#request-timing), the eight-row path won two of four warm pairs. Its paired median speedup was 1.001×. Median time from launch to the first complete reply rose from 9.61 to 16.08 seconds. Replaying the delivered tokens reproduced all 6,233,728 checked scores after the first token.

The [Win64 bridge tests](mxfp4-mapped/win64/README.md) exercised three experimental assembly entry points on Linux. The first test accidentally used an earlier header and reached only one of them. The corrected test and a fresh replay of the Windows object each reached all three and matched 309,760 FP32 values. The earlier Linux model timings used a separately linked implementation.

## Can a much smaller model guess the next token?

The [SmolLM2 drafting experiment](oss-assistant/README.md) translates suggestions from an 88 MiB Q4_0 model into GPT-OSS tokens. On six prompts the target accepted 47 of 63 offers and used 363 calls after prefill, down from 410. All 416 delivered IDs matched. The grouped and singleton verification paths agreed on 86,870,016 FP32 scores per path, including rejected guesses.

**Keep direct generation for this workload.** Complete replies took 37.68 and 37.41 seconds directly, compared with 38.92 and 37.10 seconds with drafting. Each pass avoided 3.71–3.87 seconds of work, but wider target calls cost an extra 2.85–3.08 seconds and drafting added 1.67–1.76 seconds. Variation in the remaining single-token calls was large enough to change the winner. These two passes reversed the order for each prompt and kept both models warm in one process. The 1.59 seconds of setup and HTTP delivery are outside the comparison.

[Per-step accounting](oss-assistant/costs/README.md) found that the assistant spent 2.571 of its 3.425 seconds on calls that offered no token. Most of that time went to predictions whose top two scores were less than three points apart. The assistant only knows this margin after it runs.

A [follow-up UTF-8 screen](oss-assistant/utf8/README.md) recovered 98 positions where the assistant had stopped early and matched 54 of 73 offers on the same examples. Only the ASCII policy above has live timing and grouped score checks.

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

To repeat the mapped prompt sweep directly, put the GGUF path in `MODEL`. The inner loop changes which setting runs first. Use `sizes=(0 480 960 240)`, `-p 0 -n 32 -r 2` for the separate generation sweep.

```bash
sizes=(0 64 96 128)
for first in 0 1 2 3; do
    for offset in 0 1 2 3; do
        rows=${sizes[$(((first+offset)%4))]}
        LLMCPU_MX_STRIP="$rows" LLMCPU_TRACE=1 build/linux/bin/llama-bench \
          -m "$MODEL" -t 3 -C 0x15 --cpu-strict 1 -ngl 0 --repack 0 -p 64 -n 16 -r 1 -o jsonl
    done
done
```
