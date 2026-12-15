# Q6_K prompt processing on AVX2 and AVX-512

In [mapped Q4_K_M models](mapped-q4.md), a subset of matrices uses Q6_K. The CPU can apply the integer scale of each 16-value group once, then reuse those weights across prompt positions. This test measures the contribution of that step to the whole model. All arms kept the GGUF in its original layout.

## Comparing the same instructions with and without Q6_K tiles

The table gives median prompt tokens per second. The control sets `LLMCPU_FOLD6=0` on the same binary and keeps the other optimizations enabled. The ratio is the median of the seven within-round ratios. A win means the tiled setting finished the same prompt workload faster in that round. The two speed columns can have a different ratio because the fastest and slowest rounds for each setting can differ.

| Model | CPU path | Control | Tiled | Paired gain | Wins |
|---|---|---:|---:|---:|---:|
| [Granite MoE](q6-tiles/fold-granite-moe.json) | AVX2 | 313.74 | 337.46 | 1.007× | 4/7 |
|  | 256 | 368.76 | 406.90 | 1.051× | 5/7 |
|  | 512 | 377.51 | 448.49 | 1.070× | 6/7 |
| [Qwen2.5 1.5B](q6-tiles/fold-qwen2.5-1.5b.json) | AVX2 | 152.89 | 139.70 | 0.941× | 3/7 |
|  | 256 | 158.41 | 195.96 | 1.123× | 6/7 |
|  | 512 | 161.04 | 203.81 | 1.274× | 7/7 |
| [Danube3 500M](q6-tiles/fold-danube3-0.5b.json) | AVX2 | 414.78 | 469.07 | 1.183× | 6/7 |
|  | 256 | 492.21 | 499.64 | 1.015× | 4/7 |
|  | 512 | 515.98 | 557.01 | 1.160× | 5/7 |

The 256-bit path won six of seven prompt comparisons on Qwen2.5 1.5B. The largest AVX2 gain came on Danube3. AVX2 was 5.9% slower on Qwen2.5. There was substantial timing variation even in the generation control. On Qwen2.5 with AVX2, the paired generation ratio ranged from 0.88× to 1.32× and the median was 0.95×. On Danube3 with 256-bit VNNI, that median was 0.80×. Use a local comparison before assuming small differences will repeat.

The AVX2 path uses `VPMADDWD` and `VPADDD`. The 256-bit path uses `VPDPWSSD` with the AVX-512VL encoding on this machine. Both apply [three groups of eight weights](../../src/desktop/kquants.S) to four inputs at a time. For selected experts the driver gathers just the requested inputs and puts each output back in its original slot. The [512-bit path](../../src/desktop/fold6_512.inc) already used a 16-position tile. Its control here measures how much that existing code contributes. The same barrier and per-worker workspace serve all three paths.

This experiment used a Linux VM with an AMD EPYC 9V74, a four-CPU quota, 16 GiB of RAM and three pinned workers. The 256-bit tests show which instructions ran on this hardware. They cannot establish throughput on a laptop or a different CPU. All measurements were CPU-only.

## AVX2 follow-up

The original AVX2 win on Danube3 and loss on Qwen2.5 both changed direction in a second run. It used the same binaries, GGUF files, workers and 256-token prompts. The shorter rotation covered stock, AVX2 and AVX2 without Q6_K prompt tiles. Each of six rounds measured three repetitions after warm-up. Generation used 12 tokens. All three models again matched the score hashes above.

| Model | Control tokens/s | Tiled tokens/s | Prompt gain | Wins | Generation ratio |
|---|---:|---:|---:|---:|---:|
| [Granite MoE](q6-tiles/narrow-256-granite-moe.json) | 362.85 | 372.87 | 1.005× | 3/6 | 1.038× |
| [Qwen2.5 1.5B](q6-tiles/narrow-256-qwen2.5-1.5b.json) | 153.52 | 157.55 | 1.022× | 3/6 | 0.937× |
| [Danube3 500M](q6-tiles/narrow-256-danube3-0.5b.json) | 434.88 | 415.56 | 0.968× | 2/6 | 0.892× |

The generation ratios are a noise check because no prompt tile runs on a single token. Pooling both experiments, the AVX2 path won 21 of 39 prompt pairs with a median ratio of 1.019×. **These results show no consistent whole-model AVX2 advantage on this host.** Use the control on your own model to decide whether to keep the default. A CPU with 256-bit VNNI or AVX-512 uses a different kernel.

## What was checked

Seven settings rotated through all seven launch positions. One used the original kernels throughout. The other six paired the three instruction sets with Q6_K tiles on and off. An independent b13171 build checked the same scores before timing. The [benchmark](../../scripts/bench_avx512.py) required the Q6_K prompt trace when enabled and rejected it in disabled controls. Granite also exercised the routed tile on each CPU path.

The seven settings each matched **106,289,496 FP32 scores** across the tested models. The input, top-token and full-score digests also matched the [earlier independent checks](mapped-q4/verified) for the same files. These repeat checks overlap with the earlier totals. Separate unit tests covered all 16,384 code and scale combinations, extreme inputs, padded destinations, noncontiguous expert outputs and GGML graphs that cross a 256-token boundary. The AVX2-only build and Haswell emulation also passed the focused check.

The timings use `llama-bench` synthetic IDs and exclude launch and tokenization. Each invocation warms up before processing prompts of 256 tokens and separate 16-token generation streams. Within a round the rate is the median of two measured repetitions. The linked records include raw generation times. Single-token generation cannot use these prompt tiles and provides a check on timing variability.

## Reproduce

Build the [Linux desktop runtime](../../DESKTOP.md#linux-x86-64) and [independent score checker](mxfp4.md#reproduce). Match the CPU list and mask to three available logical processors. Use `--only-avx2` in place of `--include-avx2` for an AVX2 machine without AVX-512 VNNI. That comparison has three settings.

~~~sh
models="granite-moe qwen2.5-1.5b danube3-0.5b"
python3 scripts/fetch_desktop.py $models
for model in $models; do
    repeats=2
    taskset -c 0,2,4 python3 scripts/bench_avx512.py "$model" \
        --threads 3 --mask 0x15 --no-repack --include-avx2 --compare-fold6 \
        --reference-dir build/upstream/bin --prompt 256 --generate 16 \
        --repeats "$repeats" --out "local-runs/fold-$model.json"
done
LLMCPU_VNNI=0 LLMCPU_TRACE=1 build/linux/bin/check-kquants --fold6
~~~


For the AVX2 follow-up, use the same model list and CPU placement.

~~~sh
for model in granite-moe qwen2.5-1.5b danube3-0.5b; do
    taskset -c 0,2,4 python3 scripts/bench_avx512.py "$model" \
        --threads 3 --mask 0x15 --no-repack --only-avx2 --compare-fold6 \
        --reference-dir build/upstream/bin --prompt 256 --generate 12 \
        --rounds 6 --repeats 3 --out "local-runs/narrow-256-$model.json"
done
~~~
