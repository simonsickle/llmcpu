# Sixteen Q8_0 prompt tokens at a time

Qwen3 0.6B uses Q8_0 for most of its matrices. The earlier [operator profile](avx512.md#where-the-cpu-spends-time) put 88% of prompt operator time in these dense products. The [new kernel](../../src/desktop/q8tile_512.inc) computes three output rows for 16 positions at once on a CPU with AVX-512 VNNI. There is no pack file to prepare. The default path keeps the model in its original format and uses the existing 144 KiB of scratch per worker.

For generation on the same model, see the [AVX2 and VNNI row scheduling measurements](q8-rows.md). Those runs compare the single-token products and work assignments independently.

An [experimental partial-panel kernel](q8-tails/README.md) reuses the 16-token product for a final group of 12–15 inputs. The study records which shapes reached the kernel and checks full final-position scores on Qwen3 0.6B.

The [96 paired short-prompt trials](q8-tails/summary.md) showed why prompt length matters. Padding the only group ran at 0.745× the original speed on 12–15 tokens, winning 7 of 32 pairs. Padding the second group ran at 1.100× on 28–31 tokens, winning 24 of 32. At 30 tokens it won all eight pairs. At 31 it won four. Unchanged control lengths gave 1.017×. These are warm prompt times on one VM, with no cache reuse or server startup in the timing. The production remainder path is unchanged.

On the [mapped CPU server](partial-panels/requests/summary.md), restricting padding to 28–31 tokens gave a 1.069× first-token ratio and a 1.032× whole-request ratio across the four lengths. The unchanged 15- and 32-token controls gave 1.125× and 1.038× respectively. The twelve paired launches were too variable to establish a request-level benefit. The [expanded score checks](partial-panels/scores/summary.md) matched upstream at every tested position.

## Throughput

The new kernel achieved **1.28× the prompt throughput of the prior AVX-512 build** in the median of 15 round pairs. It won 13 of those pairs. Against native llama.cpp it won 15 of 15, with a paired median of **1.42×**. The three prompt lengths received equal weight. The 16-token tile never runs on single-token generation. The paired generation ratio against the previous version ranged from 0.82× to 1.62× with a median of 1.10×. We see no consistent improvement in generation.

The first column is the prompt length. All rates are tokens/s. Generation is a separate 16-token run from an empty context, repeated as a control for every prompt length. The last two columns give median paired speedups of the new 512-bit path and its wins in five rounds. Each record contains the raw times, file hashes and CPU dispatch evidence.

| Prompt size | Workload | Stock AVX2 | Native | 256-bit VNNI | Prior 512 | New 512 | vs prior 512 | vs native |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| [64](q8-prompts/qwen3-0.6b-p64.json) | Prompt | 169.44 | 198.72 | 156.09 | 192.86 | 282.88 | 1.483× (5/5) | 1.423× (5/5) |
|  | Decode | 38.36 | 36.03 | 34.12 | 39.43 | 43.18 | 1.099× (3/5) | 1.178× (4/5) |
| [256](q8-prompts/qwen3-0.6b-p256.json) | Prompt | 164.91 | 217.56 | 177.28 | 268.13 | 348.60 | 1.300× (4/5) | 1.484× (5/5) |
|  | Decode | 38.37 | 40.66 | 43.94 | 43.82 | 44.08 | 0.924× (2/5) | 1.045× (4/5) |
| [509](q8-prompts/qwen3-0.6b-p509.json) | Prompt | 125.62 | 182.03 | 165.26 | 209.95 | 254.08 | 1.193× (4/5) | 1.301× (5/5) |
|  | Decode | 39.07 | 36.98 | 38.24 | 37.26 | 48.28 | 1.138× (5/5) | 1.441× (4/5) |

We used one Linux VM with an AMD EPYC 9V74, 16 GiB of memory and a four-CPU quota. Three workers ran on logical CPUs 0, 2 and 4. The [prior build](https://github.com/simonsickle/llmcpu/commit/2bf855c12950d822c3c833d98b81179ffbb70712fc43b41ecf44c96e2477b2f5) and the candidate came from separate source snapshots with the same Release configuration. The 256-bit path used EVEX with AVX-512VL. Native is the unmodified [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/tree/88405c1afe4557e6e90e078650d94d61a3a568aa) compiled with native CPU features, used only for timing. All measurements used the same GGUF, zero GPU layers and disabled repacking.

Each round rotated the starting implementation. Each invocation warmed up, then ran three measured repetitions of both workloads. The rates above are medians of the within-round median rates. Speeds varied across rounds on this shared machine, so dividing those rates can give a different number from the median paired speedup. The timer measures synthetic token processing in `llama-bench`. It excludes startup, sampling, tokenization and client work.

## Warm server requests

We also sent uncached text through the CPU server. Each completion used 16 generated tokens. Times are milliseconds from sending the request. The client includes tokenization and streaming, excluding server startup. **Prior** is the earlier AVX-512 build. **Off** uses the new executable with `LLMCPU_NO_Q8_TILE16=1`. **On** uses its defaults. Gains are medians of paired times with the number of faster rounds in parentheses.

| Prompt tokens | First token prior | Off | On | On vs prior | Completion prior | Off | On | On vs prior |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 315 | 326 | 258 | 1.22× (4/6) | 797 | 776 | 668 | 1.15× (4/6) |
| 256 | 1,260 | 1,221 | 899 | 1.58× (5/6) | 1,778 | 1,718 | 1,279 | 1.42× (6/6) |
| 509 | 2,725 | 2,819 | 1,933 | 1.50× (6/6) | 3,343 | 3,348 | 2,444 | 1.42× (6/6) |
| 2,048 | 15,098 | 14,050 | 12,160 | 1.25× (6/6) | 15,932 | 14,789 | 12,950 | 1.23× (6/6) |
| Code, 19 | 106 | 108 | 116 | 0.69× (1/6) | 589 | 538 | 593 | 0.87× (2/6) |

Against **Off**, first-token speedups for 256, 509 and 2,048 inputs were 1.30×, 1.42× and 1.12×. Completion speedups were 1.31×, 1.33× and 1.10×. Each improved in six of six rounds. At 64 inputs, **On** won only half the rounds against **Off**. The short Python completion slowed down. Its first-token times varied widely, including one 287 ms sample.

The [raw data](q8-prompts/server.json) includes all 90 timed requests from 18 server launches. Each launch began with a 32-token warm-up. We varied the server and request order and used a 4,096-token context. All matching prompts produced identical input IDs, output IDs and completion text across builds. The kernel markers describe the entire process, including warm-up. They do not identify the exact matrices reached by each request.

To repeat the three-way test, preserve the earlier server and current server in separate directories as below. The [runner](../../scripts/bench_kernel_requests.py) also works with just the current build if you omit `--previous`.

```sh
taskset -c 0,2,4 python3 scripts/bench_kernel_requests.py --model qwen3-0.6b \
  --current build/q8-final --previous build/q8-before --rounds 6 \
  --threads 3 --mask 0x15 --steps 16 --inputs 64 256 509 2048 code \
  --out local-runs/q8-server.json
```

### Short requests

A [follow-up run](q8-prompts/short.json) used eight generated tokens and rotated ten inputs across ten pairs of launches. The table compares **Off** and **On** on the same Qwen3 file, workers and binaries as above. Times are medians in milliseconds. The last column in each group gives the paired speedup and wins.

| Input tokens | First token off | On | Speedup | Completion off | On | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 86.8 | 101.1 | 0.84× (1/10) | 285.6 | 326.5 | 0.84× (2/10) |
| 19 | 107.2 | 106.5 | 0.97× (4/10) | 309.0 | 326.9 | 0.91× (2/10) |
| Code, 19 | 109.2 | 102.6 | 1.08× (8/10) | 305.0 | 309.1 | 0.94× (2/10) |
| 23 | 120.5 | 122.2 | 1.01× (5/10) | 343.2 | 328.2 | 1.01× (5/10) |
| 24 | 123.5 | 136.9 | 0.97× (4/10) | 326.3 | 359.5 | 0.92× (4/10) |
| 28 | 148.0 | 153.7 | 0.96× (4/10) | 363.2 | 360.4 | 0.98× (3/10) |
| 31 | 172.9 | 169.3 | 1.00× (5/10) | 384.7 | 386.4 | 0.91× (4/10) |
| 33 | 191.3 | 148.4 | 1.31× (10/10) | 407.4 | 369.6 | 1.11× (8/10) |
| 48 | 234.0 | 201.3 | 1.14× (7/10) | 464.5 | 414.5 | 1.19× (7/10) |
| 64 | 358.6 | 259.6 | 1.40× (8/10) | 573.8 | 462.5 | 1.25× (7/10) |

Only the 33-, 48- and 64-token inputs improved median completion time by more than 2%. At 16 inputs, **Off** was faster in eight of ten completions. The two 19-token inputs differed in first-token behavior and both lost completion time. These results support testing a different minimum length on this CPU. The exact crossover can depend on the model and machine.

To repeat, use the previous command without `--previous`, with `--inputs 16 19 code 23 24 28 31 33 48 64 --rounds 10 --steps 8` and a fresh output file. To time 32 tokens, pick a different warm-up length with `--warmup 64`.

## What the kernel changes

Each AVX-512 register holds the same four-product subtotal for 16 tokens. The [driver](../../src/desktop/q8tile_512.hpp) transposes the activations and adds 128 to each signed byte. It decodes three rows of weights once and subtracts `128 × sum(weights)` for each group of four products. When the input is narrow enough, up to four groups of 16 positions reuse that work. The 24 FP32 accumulation chains keep the original scale multiplication, FMA and horizontal reduction order. A late −128 activation declines the entire tile before any output is written. This preserves GGML's signed-byte negation behavior. Remaining positions use the existing row kernels.

We also found a signed-zero difference in the older row path under round-toward-negative-infinity. If a quartet cancels exactly, converting its integer sum yields +0. Subtracting identical FP32 values in that mode yields −0. The wide kernel uses embedded round-to-nearest for the exact integer conversion alone. Narrow VNNI panels using this subtraction fall back in downward rounding mode. The caller's rounding controls stay in effect for the remaining arithmetic. [Tests](../../tests/rows_512.inc) cover Q5_0 and Q8_0 with all four rounding directions and both signs of each scale. The [Q4_0 test](../../tests/q40.inc) exercises the same fallback on repacked weights.

## Score checks

All 69,282,816 logits from 456 fixed positions, input IDs and top choices matched bit for bit across the unchanged upstream AVX2 reference, in-build stock, 256-bit VNNI and both 512-bit builds. All three timing records run that same check. Its logit SHA-256 matches the [independent reference](avx512/independent/qwen3-0.6b.json).

A [second test](q8-prompts/tail-checks.json) requested every score for a full batch of 64, 256 or 509 positions after a one-token prefix, including the final 13 positions of the odd-sized batch. All **125,954,944** scores matched the reference, the previous build and the new build with the tile disabled. These records use fixed text IDs. The three inputs overlap. To check a batch directly, compare the stream hashes printed by these commands in Bash.

```sh
set -eo pipefail
model=models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf
for n in 64 256 509; do
    for dir in build/upstream/bin build/q8-before build/linux/bin; do
        LLMCPU_CHECK_ROW_MAJOR=1 LLMCPU_TRACE=1 taskset -c 0,2,4 \
          "$dir/check-desktop-logits" "$model" 3 3 "$n" 1 "$n" | sha256sum
    done
    LLMCPU_NO_Q8_TILE16=1 LLMCPU_CHECK_ROW_MAJOR=1 taskset -c 0,2,4 \
      build/linux/bin/check-desktop-logits "$model" 3 3 "$n" 1 "$n" | sha256sum
done
```

## Reproduce on Linux

Follow the [independent and native build instructions](mxfp4.md#reproduce). Save the previous build's `llama-bench` and `check-desktop-logits` together in `build/q8-before`. Adjust the thread count and affinity to available CPUs. Keep them identical for both builds.

```sh
python3 scripts/fetch_desktop.py qwen3-0.6b
for n in 64 256 509; do
    taskset -c 0,2,4 python3 scripts/bench_avx512.py qwen3-0.6b \
      --bin-dir build/linux/bin --previous-avx512-dir build/q8-before \
      --reference-dir build/upstream/bin --native-dir build/native/bin \
      --no-repack --threads 3 --mask 0x15 --prompt "$n" --generate 16 --repeats 3 \
      --out "local-runs/q8-p$n.json"
done
```

Use `LLMCPU_TRACE=1` with the CPU binary to check for `llmcpu Q8_0 16-token prompt AVX-512 VNNI`. To test the same binary with the new tile disabled, set `LLMCPU_NO_Q8_TILE16=1` on the binary directly. The benchmark runner clears inherited kernel settings when building its comparison arms.
