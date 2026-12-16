# Smaller Q8 activation panels for mapped MXFP4 expert products

[Guard results and timing tables](summary.md) · [Build inputs](build.json) · [Build and test logs](native.json.gz) · [Timing inventory](captures.json)

**Both paths matched GGML on all 26,208 FP32 outputs in the guarded test.** The compact kernel computes the activation panel for eight routed inputs in 25,920 bytes, down from 48,960 bytes at width 2,880. The archive contains the object hashes and test logs. All executions used Linux. The Windows x64 result covers assembly only.

This single-worker experiment applies [STBLarge §2.4](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf) to the GPT-OSS 20B prompt path. The report describes sharing a weight read across multiple positions while preserving the order of arithmetic for each result. In this test a pair of weight rows also supplies the integer corrections for five to eight routed inputs. The benchmark generates synthetic GGUF-layout strips. It measures no model loading, routing, thread scheduling, full prompt, disk or GPU performance.

## Arithmetic

The original [row kernel](https://github.com/simonsickle/llmcpu/blob/58985ff/src/desktop/mxrows_512.inc) adds 12 to each doubled E2M1 weight to get the unsigned multiplicand for VPDPBUSD. The activation panel stores a signed-byte vector and a correction of `-12 * sum(x)` per group of four products, for each input.

The [candidate](compact.inc) keeps the E2M1 bytes signed and stores each Q8 activation byte with its high bit flipped. Interpreted as unsigned this is `x + 128`. For each group of four products the identity is

~~~text
sum((x + 128) * w) - 128 * sum(w) = sum(x * w)
~~~

VPMADDUBSW multiplies the signed weights by unsigned 128 and adds adjacent pairs. Each result has magnitude at most 3,072, so saturation is impossible. VPMADDWD multiplies those pairs by signed −1 and adds them to create the correction. Each weight row keeps one such vector, reused across the input group. VPDPBUSD completes each integer dot. The two paths use the same E8M0 lookup, FP32 scale multiplication, fused accumulation into separate even and odd block chains, and horizontal reduction. Any activation equal to −128 declines the entire strip before the first output write because the original x86 sign operation treats that value specially.

At width 2,880 there are 45 pairs of 32-value blocks. Each panel reserves 64 bytes per pair for FP32 scales. The following sizes include that reservation. The largest candidate panel is smaller than the nominal 32 KiB L1 data cache on Zen 4. Weights, stack, cache indexing and other loads can still displace it.

| Routed inputs | Original bytes | Compact bytes | Saved bytes |
| ---: | ---: | ---: | ---: |
| 5 | 31,680 | 17,280 | 14,400 |
| 6 | 37,440 | 20,160 | 17,280 |
| 7 | 43,200 | 23,040 | 20,160 |
| 8 | 48,960 | 25,920 | 23,040 |

Per two rows and eight inputs the inner loop avoids 512 correction bytes per block pair and performs four extra integer multiply-add instructions. For a 128-row strip that removes 1,474,560 bytes of logical correction loads. This counts loads executed by the processor. It does not measure physical RAM traffic. The experiment leaves the existing 144 KiB scratch allocation unchanged.

## Check the archive

From the repository root with Python 3.11 or newer, use the following commands. The offline check compares the three linked GGML library hashes to the [normal build](../../kv-wide/four/rebuild/build.json) and reconstructs the assembly include from the captured source. No local desktop build, model or AVX-512 CPU is needed for these commands.

~~~bash
set -euo pipefail
d=results/desktop/mxfp4-panel/compact
(cd "$d" && sha256sum --quiet -c SHA256SUMS)
python3 -BS "$d/collect.py"
python3 -BS "$d/test_collect.py" -v
~~~

Run the collector with `--require quick`, `--require stream` or `--require confirm` to demand that particular sweep. Use `--complete` to require all three. [The collector](collect.py) verifies the exact shape list, CPU 1, seed, visit count, pair order, score counts, nonzero durations, original console text and SHA-256 receipts for each available sweep. It regenerates all reported results. Each compressed file is a JSON object mapping filenames to their UTF-8 contents. The archive includes the native assembly input before inclusion of the extra kernel, original guard logs and tool output. It stores hashes of executables and libraries.

## Rebuild and verify on Linux x86-64

Use [the source revision at capture](https://github.com/simonsickle/llmcpu/tree/58985ff) with the [pinned b13171 dependency](https://github.com/ggml-org/llama.cpp/tree/88405c1afe4557e6e90e078650d94d61a3a568aa), GNU C++, Python 3.11 or newer and an AVX-512 VNNI CPU. Keep `d` set to the absolute path to this published directory. Build the normal Linux desktop runtime first and run the following commands from that checkout. The historical run linked against the separate [clean build](../../kv-wide/four/rebuild/README.md). Toolchain or path changes can produce different object hashes. Substitute a free CPU number and a new output directory on a filesystem that permits executing programs. The default static archive directory is `build/linux/llama/ggml/src`. Set `MX_LIB` to select another normal Linux build of the same source.

~~~bash
set -euo pipefail
w=$(mktemp -d)
taskset -c 1 bash "$d/build.sh" "$w/native"
taskset -c 1 bash "$d/sweep.sh" "$w/native" "$w/quick" quick
taskset -c 1 bash "$d/sweep.sh" "$w/native" "$w/stream" stream
taskset -c 1 bash "$d/sweep.sh" "$w/native" "$w/confirm" confirm
python3 -BS "$d/summarize.py" "$w/confirm" --native "$w/native"
~~~

The [build script](build.sh) copies the original assembly driver and inserts a single include before the shared row macros are released. The reference keeps the ordinary assembly and C++ entry points. The [new wrapper](compact.hpp) uses independent symbols and the same public MXFP4 eligibility checks. The build records source, archive, assembly and binary hashes. For a separate Windows assembly check set `COFF=1` and `ZIG_PYTHON` to a Python interpreter with the ziglang package. Cross-assembly alone establishes no Windows execution or speed.

The [probe](probe.cpp) compares both kernels directly with the [b13171 x86 GGML row dot](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cpu/arch/x86/quants.c#L1000-L1045) using byte comparisons. Protected boundaries test both ends of contiguous buffers, padded weight rows, scattered activation pointers and the exact compact panel size. Inputs cover all E8M0 byte values, extreme codes, signed zeros, four rounding directions and settings for flushing subnormals and treating denormal inputs as zero. The probe also checks the panel preparation and compares the floating-point status after each kernel. Each individual exceptional input, short workspace, unsupported shape or forced software fallback must leave the output untouched.

## Timing protocol

Each case runs in one process bound to one logical CPU. The program creates distinct banks of row-major 17-byte MXFP4 blocks, Q8_0 activations and scattered outputs. Normal weights have uniform exponent bytes in 116–131 and random payloads. Each Q8 block has one extremal code, centered signed codes and a finite scale. These are synthetic values. An input spacing of four places successive available inputs four vectors apart, as can happen with distinct expert slots. The same nonmonotone permutation selects input rows for both paths.

Before timing, GGML computes every reference value. Both paths run a full checked warm-up. Then each pair alternates which path goes first. One timed interval includes all visits to weight banks, including panel preparation, assembly and scattered result writes. It excludes input generation, reference products and result checks. After each interval, all final bank outputs and padding are checked against the reference. Repeated writes to a bank within an interval count only once toward the reported checks. A fallback or mismatch fails the run.

* `quick` tests all four input counts with one 128-row strip at stride one and 16 strips at stride four. Both settings run 12 pairs. The stride and bank count change together.
* `stream` uses 512 strips of 128 rows at stride one for the same four input counts. The weights occupy 95.625 MiB. Each interval visits each bank once.
* `confirm` crosses the 64- and 128-row shapes with both input spacings and one or 512 banks, for eight inputs and 24 pairs.

For another shape, append width, output rows, inputs, banks, pairs, visits, input spacing and seed. Use an even number of pairs, a positive multiple of the bank count for visits and a multiple of 64 for width. Use a new output directory for every invocation.

~~~bash
taskset -c 1 bash "$d/sweep.sh" "$w/native" "$w/custom" custom 4096 128 8 16 12 128 4 230
~~~

The [summary generator](summarize.py) checks each captured plan, arm order, positive elapsed times, score counts and checksums. The microsecond columns are separate medians per strip. The ratio is the median of original time divided by compact time within each pair. MAD is the median absolute deviation of those ratios. Wins count strict reductions. The two order columns report subset medians. An application decision also needs a real-model prompt comparison, verified dispatch, complete score checks and an end-to-end timing study.
