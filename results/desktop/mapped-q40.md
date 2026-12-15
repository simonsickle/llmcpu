# Running Q4_0 and Q5_0 directly from a GGUF

On three CPU workers, SmolLM2 135M Q4_0 reached **965 prompt tokens/s and 205 generated tokens/s** with AVX-512 VNNI. Against a native llama.cpp build on the same CPU, the paired gains were 1.55× and 1.59×. Qwen2.5 1.5B Q4_0 reached **95.95 prompt tokens/s and 23.07 generated tokens/s**, 1.66× and 1.40× native llama.cpp. Both models run directly from the original file without a second weight pack.

Use the [desktop build](../../DESKTOP.md#linux-x86-64) and a pinned download.

```sh
python3 scripts/fetch_desktop.py qwen2.5-1.5b-q4-0
python3 scripts/local.py qwen2.5-1.5b-q4-0 "Explain a cache miss." --weights mapped --ctx 2048 --steps 64
```

The loader still chooses its usual layout unless you ask for `mapped`. Repacking can change floating-point reductions and even the next token. Compare each layout against its own reference.

A [follow-up on the Q4_0 prompt kernels](q40-prompts/README.md) added AVX2 and 256-bit VNNI support for eight or more input positions. For 128-token prompts the median paired gains over the same build with this change disabled were 1.43× and 1.95× on SmolLM2, and 1.21× and 1.80× on Qwen2.5. The tables below describe the earlier implementation.

A separate [experiment on the 8,960-input projection](q40-split/README.md) kept partial sums in the existing worker buffer across slices. It improved warm Qwen prompt evaluation by about 11% at 128 and 256 tokens on the same AVX-512 CPU. The fresh-process comparison gave 0.975× at 128 tokens. The report includes the candidate patch, both sets of results and a profiler for replay.

For shorter prompts, a [partial-panel experiment](partial-panels/README.md) filled spare AVX-512 lanes on the ordinary and 8,960-input projections. On Qwen2.5 1.5B, the [four lengths from 28 to 31 tokens](partial-panels/requests/summary.md) together ran 1.097× as fast in twelve paired server trials. The English question at 28 tokens gave 0.983×. The large launch-order effect and variation across inputs make this an experimental result.

## Throughput on the release build

Rates are medians in tokens per second. **Gain** compares each ISA with the same binary at that width with only the relevant new products disabled. **Wide off** gives the rate for that AVX-512 control. **Native** is an independently optimized llama.cpp b13171 build. The ratios are medians of within-round ratios, so dividing the displayed rates can give a different number. Parentheses count strict wins.

| Model | Work | AVX2 | Gain | 256-bit VNNI | Gain | AVX-512 | Gain | Wide off | Native | Wide / native |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [SmolLM2 Q4_0](mapped-q40/smol.json) | prompt | 507.74 | 1.19× (6/8) | 476.84 | 0.99× (4/8) | 964.54 | 2.08× (8/8) | 422.82 | 622.32 | 1.55× (7/8) |
| [SmolLM2 Q4_0](mapped-q40/smol.json) | decode | 181.09 | 1.23× (8/8) | 194.09 | 1.42× (8/8) | 204.99 | 1.45× (8/8) | 139.24 | 133.75 | 1.59× (7/8) |
| [Qwen2.5 Q4_0](mapped-q40/qwen.json) | prompt | 43.24 | 0.91× (2/8) | 44.68 | 1.05× (5/8) | 95.95 | 1.96× (8/8) | 50.68 | 59.95 | 1.66× (8/8) |
| [Qwen2.5 Q4_0](mapped-q40/qwen.json) | decode | 22.48 | 1.47× (8/8) | 25.26 | 1.49× (8/8) | 23.07 | 1.46× (8/8) | 16.42 | 16.85 | 1.40× (8/8) |
| [SmolLM2 Q5_0](mapped-q40/five.json) | prompt | 418.40 | 0.97× (3/8) | 633.04 | 0.99× (4/8) | 970.43 | 1.54× (8/8) | 749.37 | 581.76 | 1.66× (8/8) |
| [SmolLM2 Q5_0](mapped-q40/five.json) | decode | 130.12 | 1.31× (5/8) | 134.34 | 1.10× (7/8) | 130.00 | 0.95× (3/8) | 158.95 | 102.66 | 1.35× (7/8) |

On Qwen2.5 the fastest prompt rate came from AVX-512. The highest median generation rate came from 256-bit VNNI at 25.26 tokens/s. Full-width AVX-512 beat both its disabled control and native llama.cpp in all eight rounds of each workload.

The five-bit rows refer to the mixed `smollm2-135m` Q4_K_M file. It has 166 Q5_0 matrices and 16 Q4_K matrices. The separate [Q5_K_M results](mapped-q5.md) use a different format.

In this first release all three widths accelerated Q4_0 generation, and only full-width AVX-512 used the new prompt path. On Q5_0, only the two narrower widths used the new generation kernels. Full-width Q5_0 kept its previous generation kernel and changed prompt processing. Its generation control still came out ahead in five of eight rounds. Narrow prompt differences and wide Q5_0 generation differences in this table should be treated as controls. The processor, host load, model size and layout all matter.

### Does the prompt switch affect generation?

The mixed SmolLM2 file gave a wide generation ratio of 0.90× in the pilot and 0.95× on the release build. The [generation-only repeat](mapped-q40/five-decode.json) reversed direction. It measured **1.04×** with the prompt path enabled, winning 8 of 12 pairs. Individual ratios ranged from 0.90× to 1.39×. Both settings logged the same AVX-512 Q5_0 row kernel in every process, with no compact or 16-token prompt calls. These controls give no consistent evidence of a change in wide generation speed.

The repeat used the same release executable and GGUF, alternating which setting ran first. It ran 96 generated tokens twice after warmup, with zero prompt tokens. To reproduce, set `LLMCPU_STOCK=0 LLMCPU_AVX512=1 LLMCPU_TRACE=1` and use `llama-bench -m FILE -t 3 -ngl 0 -o jsonl -r 2 -p 0 -n 96 --repack 0 -C 0x15 --cpu-strict 1` on the three selected CPUs. Leave both Q5_0 switches unset for one process and set `LLMCPU_RAW_Q50=0 LLMCPU_Q50_PROMPT=0` for its control.

### Should generation use narrower registers?

The first Qwen runs sometimes favored the 256-bit mode during generation. To isolate the cause, a separate development build changed **only the mapped Q4_0 single-token matrix-vector kernel** from 512 bits to 256 bits. It kept the wide prompt kernels and all other CPU dispatch choices. A third control restricted the entire runtime to 256 bits. Every arm matched all 456 reference score vectors for its GGUF.

| Model | Wide | Mixed | All 256-bit | Mixed / wide | Mixed wins |
|---|---:|---:|---:|---:|---:|
| [SmolLM2 135M](mapped-q40/width-smollm2-135m-q4-0.json) | 192.41 | 196.19 | 175.20 | 0.960× | 3/6 |
| [Qwen2.5 1.5B](mapped-q40/width-qwen2.5-1.5b-q4-0.json) | 24.81 | 24.43 | 24.42 | 1.003× | 3/6 |

These are median generated tokens/s for 48 steps, two repetitions per launch, three workers and six balanced rounds. The ratio is the median within rounds. The 32-token prompt test used the same wide kernels in the first two arms, yet the paired ratio varied from 0.980× on Qwen to 1.129× on SmolLM2. The measurements give little reason to make a special width exception for generation. The all-256 control used the original GGML Q4_0 prompt path. The mixed dispatch was confined to the trial build.

## Initial trials

These measurements used development binaries with the new products explicitly enabled. They have separate hashes and are kept apart from the release measurements. The initial Q4_0 runner verified the absence of the new products in its controls. The release runner also requires a positive stock marker.

| Model | Work | AVX2 | Gain | 256-bit VNNI | Gain | AVX-512 | Gain | Wide off | Native | Wide / native |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [SmolLM2 Q4_0](mapped-q40/pilot-smol.json) | prompt | 433.44 | 1.04× (5/8) | 420.65 | 1.03× (4/8) | 830.57 | 1.85× (8/8) | 444.02 | 527.66 | 1.48× (8/8) |
| [SmolLM2 Q4_0](mapped-q40/pilot-smol.json) | decode | 179.77 | 1.39× (7/8) | 168.08 | 1.35× (8/8) | 181.20 | 1.31× (7/8) | 129.08 | 122.85 | 1.49× (8/8) |
| [Qwen2.5 Q4_0](mapped-q40/pilot-qwen.json) | prompt | 40.44 | 0.98× (3/8) | 40.59 | 0.98× (4/8) | 93.09 | 2.15× (8/8) | 42.31 | 55.92 | 1.67× (8/8) |
| [Qwen2.5 Q4_0](mapped-q40/pilot-qwen.json) | decode | 21.90 | 1.64× (8/8) | 23.47 | 1.63× (8/8) | 23.02 | 1.53× (8/8) | 15.10 | 14.93 | 1.53× (8/8) |
| [SmolLM2 Q5_0](mapped-q40/pilot-five.json) | prompt | 389.52 | 1.05× (5/8) | 636.72 | 1.07× (5/8) | 1080.34 | 1.42× (8/8) | 746.94 | 576.17 | 1.82× (8/8) |
| [SmolLM2 Q5_0](mapped-q40/pilot-five.json) | decode | 130.13 | 1.10× (5/8) | 140.99 | 1.38× (6/8) | 147.96 | 0.90× (3/8) | 162.47 | 108.41 | 1.49× (7/8) |

## What changed

- **One token.** [Four weight streams](../../src/desktop/q40raw.inc) share one panel of Q8_0 activations and their integer corrections. Q4_0 removes 8 times the sum of each four-code group. Q5_0 removes 16 times the sum. AVX2 uses byte and word multiply-adds. The two VNNI encodings use integer dot products. Each output retains the eight FP32 accumulators and the reduction order of the original vector dot.
- **Several tokens.** The [AVX-512 row kernels](../../src/desktop/rows_512.hpp) reuse weights for small groups. For longer prompts the [three-row by sixteen-token kernel](../../src/desktop/q8tile_512.hpp) decodes weights into a bounded 144 KiB worker panel. A final Q5_0 group of 12 to 15 inputs can repeat an existing input in spare lanes. Only real results are written. No extra model-sized allocation is required.
- **Fallback.** The fast paths check row size, stride, layout and CPU support. The usual quantizer produces signed values between −127 and 127. A prequantized input can also contain −128. On x86, the pinned matrix kernel wraps signed-byte negation, while a native AVX-VNNI-INT8 build can use signed products for individual vector dots. The dispatcher probes the linked vector implementation once and preserves the appropriate reference for each call.

`LLMCPU_RAW_Q40=0` disables both mapped Q4_0 products. `LLMCPU_RAW_Q50=0` disables the narrow Q5_0 generation and prompt kernels. [Later Q5_0 prompt tests](q50-prompts/README.md) use `LLMCPU_Q50_PROMPT_256=0` to isolate just the prompt change. `LLMCPU_Q50_PROMPT=0` disables the new wide Q5_0 prompt kernels. The separate repacked Q4_0x8 experiment is unchanged.

## Verification

Every model was checked at 456 positions against an independent, unmodified llama.cpp b13171 CPU backend. The input batch sizes were 1, 3, 4, 7, 8, 17, 32, 128 and 256. The checker compares input IDs, top IDs and the byte digest of every FP32 vocabulary score. Seven settings of the candidate binary covered stock, three ISA widths and their three disabled controls. All agreed with the matching GGUF reference.

| File | Scores per setting | Baseline |
|---|---:|---|
| `smollm2-135m-q4-0` | 22,413,312 | [Mapped Q4_0](mapped-q40/initial-smollm2-135m-q4-0.json) |
| `qwen2.5-1.5b-q4-0` | 69,282,816 | [Mapped Q4_0](mapped-q40/initial-qwen2.5-1.5b-q4-0.json) |
| `smollm2-135m` | 22,413,312 | [Mixed Q4_K_M](mapped-q4/small-smollm2-135m-direct.json) |

The total is **114,109,440 scores** across the three files, counting each score once. Native llama.cpp is a timing-only control. Separate synthetic comparisons covered 312 three-worker graphs with widths 576, 1,536, 4,096 and 8,960. The direct products also passed guarded output, signed extreme, rounding and scaled graph tests. The signed-dot corner was reproduced by substituting exact signed arithmetic for one intrinsic in a private GGML test object. The host lacks native AVX-VNNI-INT8.

Run `check-kquants --q8-inputs` for 36 more graphs with an explicit −128 activation. The cases combine Q4_0, Q5_0 and Q8_0 weights, contiguous and padded inputs, and 1, 2, 5, 12, 16 or 33 positions. Each checks every score against the linked matrix or vector implementation appropriate for its layout. The mixed signed test caught a Q5_0 singleton error before the fix. Both arithmetic conventions passed afterward.

## Reproduce

The host was a Linux AMD EPYC 9V74 VM. Three workers used CPUs 0, 2 and 4. The 256-bit VNNI path used AVX-512VL. The [benchmark](../../scripts/bench_avx512.py) rotates eight modes through eight rounds. Each fresh `llama-bench` process performs its own warmup and times two repetitions each of a 128-token prompt and 24 generated tokens, using synthetic IDs. The test excludes loading, tokenization and network latency. Select three physical cores and adjust both masks to match your system.

Build the [two reference configurations](mxfp4.md#reproduce), then run the following from the repository root.

```sh
mkdir -p local-runs
for model in smollm2-135m-q4-0 qwen2.5-1.5b-q4-0 smollm2-135m; do
    python3 scripts/fetch_desktop.py "$model"
    comparison=--compare-q40
    if [ "$model" = smollm2-135m ]; then comparison=--compare-q50; fi
    taskset -c 0,2,4 python3 scripts/bench_avx512.py "$model" \
      --reference-dir build/upstream/bin --native-dir build/native/bin \
      --no-repack --include-avx2 "$comparison" --threads 3 --mask 0x15 \
      --prompt 128 --generate 24 --rounds 8 --repeats 2 \
      --out "local-runs/$model-block32.json"
done
```

On AVX2-only systems replace `--include-avx2` with `--only-avx2` and omit `--rounds 8` for one complete rotation. Use `check-kquants --raw-q40` and `check-kquants --raw-q50` to exercise the direct products without a model.
