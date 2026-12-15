# Fixed-input scheduling protocol

## Scope

The [routing study](../routes/README.md) captured a 32-token prompt and the 64 output IDs from the [database request](../../oss-assistant/raw/control.json). This experiment feeds the original 64 IDs back to the same mapped GPT-OSS 20B, in order, requesting scores at all 64 positions. Position 63 therefore predicts one token beyond the original reply. Capturing every score here makes this a verification workload. Application throughput depends on the draft policy, mismatches, cache rollback, sampling and other costs outside this test.

The tested model uses 24 layers and selects four of 32 experts for each token. Each layer applies three 2,880 × 2,880 MXFP4 expert projections. Both the ordinary row scheduler and the strip scheduler use the existing mapped AVX-512 VNNI arithmetic. A strip assigns one block of output rows within one expert to a worker. With 2,880 rows, the requested widths 64, 160 and 480 divide the work into 45, 18 and 6 strips per active expert. An expert selected by both inputs can share decoding of its weight bytes.

## Why the controls differ

* A singleton run uses the original scheduler on 64 one-input calls. All full score vectors and raw winners must agree with both independent singleton controls in [database.json](../routes/database.json).
* An ordinary paired run uses 32 two-input calls, requesting both output rows. Its baseline is the [ordinary two-input control](../routes/paired-v2.json). The two-input upstream and local controls agree with each other. They differ from sequential decoding on this history. An unchanged input sequence keeps the scheduling comparison meaningful even where the raw winners change. A speed comparison in this mode establishes no parity with singleton predictions.
* Ordered pairs use the existing LLMCPU_STABLE=15 path. Before timing, the [ordered control](../routes/paired-stable.json) must reproduce all singleton scores, winners and expert multiplicities. This is the primary case for studying verification of exact greedy decisions.

The last prompt vector and its winner are checked against the [published direct result](../../oss-assistant/raw/proof.json). The next 64 raw FP32 rows, each 201,088 values wide, are compared by individual and aggregate SHA-256. The executable checks every score for finiteness and compares the winner at each position. The Python verifier checks the same 64 reported row digests and winners against the validated reference, on every pass. The first 63 singleton continuation vectors also have a direct published reference. There is no assertion that a different context, attention window or prompt would give the same results.

## Intervention

The normal backend is linked unchanged. GNU ld wraps llmcpu_mx_strip. The wrapper always obtains the original function's result. It checks that production returns 128 rows for the 32-input prompt and zero for one- and two-input calls. All singletons and prompt rows keep those decisions. For a two-input graph only, an experimental arm substitutes its assigned nonzero strip size. Zero means that the original function supplies the production decision.

Each process uses one mapped file, one context and one strict three-worker pool, with polling disabled. The pool assigns the allowed CPU set across workers. The first callback on each worker verifies a distinct, pinned CPU. A counter on each worker's own cache line records the scheduler decisions. Every prompt requires 69 full-width gates per worker and three one-input gates from its cropped final layer. Each following call requires 72 gates per worker. This accounts for 2,304 gates per worker for a paired continuation and 4,608 for a singleton continuation. The replay checks the totals after each synchronized call. Timed executions retain these small counters in every arm.

A second linker hook forwards every llmcpu_hint call to the original function. During the warm-ups it checks the three projection names and shapes at each layer, both input slot counts, the exact mapped buffer type, the 32 expert multiplicities, the pair-kernel eligibility test and the production partition calculation. Active expert counts come from the appropriate graph's actual masks. The recorded strip count is the sum of the resulting planned partitions. Worker ticket acquisition order is unobserved. The warm-up observer is disabled during measurement. Its forwarding branch remains in the same executable for every variant.

## Timing design

Each paired process warms default, 64, 160 and 480 once each, including the full prompt and continuation. Each measured round tries all four arms. The first four rounds form a Williams design. The second four repeat those rows in reverse order. Every arm appears at each ordinal position twice. Within rounds, each ordered pair of different adjacent arms appears twice across the eight rounds.

| Round | First | Second | Third | Fourth |
| --- | ---: | ---: | ---: | ---: |
| 1 | Default | 64 | 480 | 160 |
| 2 | 64 | 160 | Default | 480 |
| 3 | 160 | 480 | 64 | Default |
| 4 | 480 | Default | 160 | 64 |
| 5 | 480 | Default | 160 | 64 |
| 6 | 160 | 480 | 64 | Default |
| 7 | 64 | 160 | Default | 480 |
| 8 | Default | 64 | 480 | 160 |

The separate singleton process has one warm-up and eight direct passes. The timing comparison for each strip width uses the corresponding default arm in its own round and mode. Comparing unpaired clock totals across the singleton, ordinary paired and ordered paired processes is descriptive only. These small samples share a host and one history. The experiment does not assume independent requests, evaluate open-ended language quality or compare against a GPU.

At the start of each pass the runner clears KV state and evaluates the prompt. For every continuation call it assembles a batch, samples Linux process counters, starts the clock, calls llama_process, waits for llama_synchronize, then stops the clock. The sum of those synchronized model intervals is the primary measure. Clock source is CLOCK_MONOTONIC_RAW. The process CPU clock surrounds the same interval. A 51,478,528-byte buffer is allocated and initialized once. Each pair or singleton output is copied after its model timer stops. The score comparisons and SHA-256 calculations run after the continuation. The separate prompt and between-call intervals stay out of the primary measure. A new unmeasured prompt between passes also means this is not uninterrupted decode.

No measured pass is excluded for page faults, scheduling noise or unfavorable order. Counters in every record use the order minor faults, major faults, block inputs, block outputs, voluntary context switches, involuntary context switches. Raw sample entries are [wall nanoseconds, CPU nanoseconds, counter deltas]. The four cumulative snapshots surround reset and prompt work, the continuation and the final score audit. Subtracting the timed samples from the continuation interval leaves all inter-call activity. Resource totals include setup, output between passes and teardown. Input hashing and process launch occur before the child's initial counters. The file checksum may warm file pages. Peak RSS is a high-water mark of the whole child.

## Reproduce on Linux

Follow the [controlled build](../README.md) and [routing capture](../routes/README.md) instructions first. Use Python 3.11 or newer, OpenSSL development headers, GCC or Clang with GNU linker wrapping, and three Linux CPUs with AVX-512 VNNI. In the current published checkout keep the same shell variables. P denotes the absolute path of the mxfp4-tickets study, SRC the isolated source checkout, WORK a fresh working directory, R the new route results including both checker build logs, and MODEL the absolute path to the pinned model. The verification helpers use the current published checkout for original prompt and score evidence. The native executable links to the isolated source checkout's production libraries.

~~~bash
set -eu
CURRENT=$PWD
D="$P/model"
M="$WORK/model"
mkdir "$M"
(
    cd "$SRC"
    bash "$D/build.sh" "$M/replay" build/linux > "$M/build.log"
)
common=(--repo "$CURRENT" --routes "$P/routes" --single "$R/database.json")
coupled=(--paired "$R/paired-v2.json")
ordered=(--stable --ordered "$R/paired-stable.json")
bench=(taskset -c 0,2,4 python3 -BuS "$D/run.py"
       --exe "$M/replay" --build-log "$M/build.log" --model "$MODEL"
       --route-log "$R/build.log" --pair-log "$R/build-pairs.log" "${common[@]}")
"${bench[@]}" --phase proof "${coupled[@]}" "${ordered[@]}" --out "$M/ordered-proof.json"
"${bench[@]}" --phase time "${coupled[@]}" "${ordered[@]}" --out "$M/ordered-time.json"
"${bench[@]}" --phase single --out "$M/single.json"
"${bench[@]}" --phase time "${coupled[@]}" --out "$M/ordinary-time.json"
python3 -BS "$D/run.py" "${common[@]}" "${coupled[@]}" --ordered "$R/paired-stable.json" --audit "$M/ordered-time.json"
~~~

The proof mode runs the warm-ups and every correctness check. Each timing process repeats its own warm-ups. Each output filename must be unused. A failed native process can leave a .partial file for diagnosis. It is excluded from evidence. The launcher works with local files and opens no network connection.

The [offline report](results.py) checks the saved records, manifest, source files and routing inputs. The SHA256SUMS file also covers the generated report. Run from the published repository root.

~~~bash
D=results/desktop/mxfp4-tickets/model
(cd "$D" && sha256sum -c SHA256SUMS)
python3 -BS "$D/test_study.py"
python3 -BS "$D/results.py" --check
~~~
