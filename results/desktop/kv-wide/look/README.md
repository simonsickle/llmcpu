# Packing adjacent keys for AVX-512 attention

[All pairwise comparisons](report.txt) · [Raw nanoseconds](raw/kvlook86-time.log) · [Kernel source](native/look.inc) · [Verifier](verify.py)

On one AMD EPYC 9V74 guest CPU, processing two consecutive cache rows together and prefetching future rows reduced the time for the attention partials by about 20%. The combination won all 48 paired comparisons against the original kernel. This is a synthetic test of part of a layer. It excludes the final reduction, other operators, the server and model loading.

| Visible keys | Original | Two keys | Prefetch only | Both | Original / both | Both faster |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,049 | 1.172 ms | 1.032 ms | 0.972 ms | 0.927 ms | 1.254× | 24/24 |
| 3,585 | 2.114 ms | 1.870 ms | 1.783 ms | 1.723 ms | 1.247× | 24/24 |

Times are medians per synthetic layer. Ratios are medians of paired times. Prefetch alone accounted for much of the benefit. Against prefetch alone the combination won 18 of 24 rounds at 2,049 keys and 19 of 24 at 3,585, with paired speedups of 1.043× and 1.036×. The [traversal experiment](../traversal/README.md) illustrates why a separate full-model measurement matters.

## Computation

The [original AVX-512 helper](../../../../src/desktop/kv512.inc) already shares each 128-element FP16 key between two FP32 queries. The [new loop](native/look.inc) shares the query loads across two adjacent keys too. It uses 512-bit shuffles to sum the same coordinates in the same order as the original four eight-lane accumulators. An odd final key uses the original routine. The online softmax and value arithmetic stay the same.

The prefetch variants hint eight rows ahead within the current run of visible keys or values. They issue T0 hints at offsets 0, 64, 128 and 192 inside the 256-byte slice. The grouped selector requires 2,048-byte key and value strides for hints. It does not read through masked holes. This proposal leaves the cache layout and weight format unchanged.

## Controls and timing

The [generator](native/prepare.py) takes the pinned [stride driver](../stride/native/bench.cpp) and puts all four choices behind the same function-pointer interface. A uses the original score and value functions. B uses the two-key loop. C combines that loop with prefetch. D adds prefetch to the original. All arms use the same worker partitioning, masks and partial storage. The harness runs three worker partitions serially on Linux CPU 0. It initializes eight synthetic layers for each length. The two layouts have 2,304 and 3,840 allocated positions.

One untimed rotation precedes all 24 permutations of the four arms at each length. Each arm appears six times in each position. Each member of a pair runs first in twelve permutations. Every interval includes all eight layers. The harness checks every output against the original outside the timed region. The [full report](report.txt) separates raw elapsed time, thread CPU time and order effects.

The [independent scalar check](native/guard.inc) compares 23,520 scores and 122,880 value coordinates per arm. It covers lengths 1–48, unaligned data, an odd stride, signed zeros, cancellation and FP16 limits. The grouped tests compare 99,840 FP32 values per arm across 48 worker chunks. There are 24 explicit declines and nine disabled configurations.

The [first guard](receipts/initial/guard.inc) injected a NaN into the final head pair and [failed](receipts/initial/selected.log) because it expected no partial writes. By that time the original implementation had finished the first fourteen heads. The corrected guard checks an early decline for zero writes and a late decline for the exact fourteen-head footprint, including unchanged padding. No timing from the rejected build is included. The [driver receipts](receipts/drivers.sha256) and [original receipts](receipts/initial/drivers.sha256) pin the two revisions. The kernel sources were identical. The [object disassembly](receipts/disassembly.txt.gz) contains ZMM conversions, FMA instructions and T0 prefetches.

## Verify without a model

Run from the repository root with Python 3.11 or newer. The default check uses only this folder.

~~~bash
d=results/desktop/kv-wide/look
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/verify.py"
python3 -BS "$d/native/test_report.py"
~~~

For the original [source revision](https://github.com/simonsickle/llmcpu/commit/4e1f8c8788b25eda5f743fdc49c1e9321d9ab1a60d528fa26a5279336d468194), add `--source` to regenerate the measured C++ inputs. With the original build directory, `--work DIR` also checks every compiled artifact.

## Repeat on Linux

Use the original x86-64 build with AVX-512 VNNI, GCC, GNU binutils, OpenSSL and the [pinned static libraries](../probe/static.sha256). The [build](native/build.sh) checks the exact source and library digests before compiling. The compiler uses AVX2 as the translation unit baseline with explicit AVX-512 target functions. Choose an unused executable scratch directory and keep CPU 0 free of other work.

~~~bash
set -euo pipefail
d=results/desktop/kv-wide/look
work=$(mktemp -d /dev/shm/kv-look.XXXXXXXX)
taskset -c 1 bash "$d/native/build.sh" "$work/build"
env -i PATH="$PATH" LLMCPU_KV512=1 LLMCPU_STOCK=0 LLMCPU_AVX512=512 \
    taskset -c 0 "$work/build/bench" --time > "$work/timing.log"
python3 -BS "$d/native/report.py" "$work/timing.log"
~~~
