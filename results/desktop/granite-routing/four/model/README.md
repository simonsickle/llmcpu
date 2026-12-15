# Four CPU workers on Granite 1B A400M

[Results](summary.md) · [Native tests](../native/README.md) · [Candidate](../candidate.patch.gz) · [Earlier three-worker study](../../model/README.md)

This study adds four workers to the experiment that schedules eight selected Granite experts in ascending ID order. Four workers take two whole experts each. The runtime retains each expert's original rank for its input and output. Both server arms load the same Granite 3.0 1B A400M Instruct Q4_K_M model and use identical AVX-512 VNNI kernels. The new scheduling path is disabled in `prior` and requested by `LLMCPU_GRANITE_ROWS=1` in `rows`. The delivered responses must agree for every repeated input within a weight layout.

## Results and scope

Four workers are available through the same [opt-in setting](../../../../../DESKTOP.md#granite-on-four-avx-512-workers) as three. The strongest case here is **mapped weights with longer replies to short prompts**. For 15 input and 64 output tokens the request ran 1.103× as fast in the first series and 1.127× in the [repeat](replication/summary.md). The new schedule won 6 of 8 pairs, then 8 of 8.

| Layout | Five-request time ratio | Time ratio after the first tokens | Wins after first |
| --- | ---: | ---: | ---: |
| Mapped, original | 1.073× | 1.079× | 7/8 |
| Mapped, repeat | 1.045× | 1.090× | 7/8 |
| Repacked, original | 1.031× | 1.012× | 5/8 |
| Repacked, repeat | 1.023× | 1.022× | 5/8 |

Each ratio divides the original schedule's time by the new schedule's time in one pair, then takes the median over eight pairs. The after-first column sums the remaining time across all five replies. The [replication notes](replication/README.md) explain why we repeated the full trial and how to read the order splits.

The advantage varied with prompt length and layout. On the 509-token mapped prompt the repeat fell to 0.984× for a full response. With repacked weights, the new schedule slowed the 128-token prompt to 0.939× and 0.869× in the two series. The four warm repacked requests together were close to even in the repeat at 0.998×. Check a representative workload before opting in.

Both layouts reproduced the 456-position b13171 reference and the two live server arms agreed on all 192 generated IDs, full score rows and text digests. The [standard Linux rebuild](rebuild/README.md) repeated both score checks. The 509-token case reaches position 539. The [earlier worker-count tests](../../../workers/kv_split/README.md) found that changing the number of CPU workers could change Granite's answer at such lengths. Here every prefill, decode and reference comparison uses four workers. A three-worker proof cannot qualify a four-worker result.

The two weight layouts have separate references. On the 15-token prompt, changing from mapped to repacked weights changed 47 of the 64 output IDs with the scheduling experiment disabled. On the 128- and 509-token prompts the IDs matched across layouts, but all corresponding FP32 row digests differed. A changed digest does not quantify the size of the numerical difference.

## Request and score checks

The [runner](run.py) adapts the earlier [model driver](../../model/run.py). The [derivation](derive.py) checks that the adaptation reproduces the measured scripts. It uses the same [query-log text prompts](../../../../../scripts/bench_desktop.py), [streamed timing checks](../../../repacked-q4/requests/run.py) and [per-position score checks](../../../batching/prefix-blocks/run.py).

- On an AMD EPYC 9V74 Linux VM, both four-worker pools can use guest CPUs 0–4. They use mask `0x1f` with no strict per-worker binding. The runner checks the client's CPU set, server pool settings, microbatch limit and the [Linux process mask check](../../../../../scripts/tune_workers.py). This does not identify the physical host cores or rule out scheduling delays.
- One server handles a fresh 15-token prompt with 32 output tokens, then four warm requests of 15 × 32, 15 × 64, 128 × 32 and 509 × 32. Each request disables prompt caching, uses temperature zero and seed one, and ignores EOS for equal work. One CPU slot has a 4,096-token context. Startup warm-up, speculative proposals and GPU layers are off. The label `cold15x32` means the server's first request. File contents may already reside in the OS cache.
- The [standalone checker](../../../../../tests/desktop_logits.cpp) verifies a separate fixed workload in three arms. The independent upstream b13171 control, candidate executable with the new path off, and the same executable with it on must agree on all 22,414,680 FP32 values by digest. New kernel markers must appear only in the enabled arm, covering both Q4_K and Q6_K in mapped mode or Q4_Kx8 and Q6_K in repacked mode.
- The live server proof checks every delivered ID against the stream, the exact score trace and SHA-256 of each pre-sampling vector with 49,155 values. Each arm contributes 9,437,760 checked scores. The 15 × 64 history covers both shorter 15 × 32 completions by exact prefix agreement.
- Replaying the three longest distinct histories with the upstream checker compares 63, 31 and 31 continuation vectors, or 6,144,375 values per layout, with the server. Every raw upstream winner matches the next delivered ID in these runs. The standalone replay emits only the vectors after prefill. Each initial prediction has the independent two-server comparison. The checks overlap and should be reported separately.
- The server uses a 256-token microbatch limit. The upstream checker feeds the 509-token prefix as 256 and 253 tokens. The resulting histories passed the independent comparison. The optional `--short` control instead uses a 512-token microbatch limit and the earlier three warm requests. Its proof is ineligible for the full schedule.

## Timing design

A timing report links to the exact bytes of its own proof. The runner checks executable and input identities, delivery, text, prompts and kernel markers. Timed launches omit score hashing. Each of eight rounds compares two fresh servers. Arm order follows AB, BA, BA, AB twice. The first request is always the same. The [four warm cases](study.py) have a balanced rotation. Within each group of four rounds every case occupies each position once and every directed adjacency occurs once.

Time to first token ends at the first streamed ID. Time after first covers the rest of the response through stream completion. P95 gap uses the nearest rank of adjacent token arrival times. The launch-through-finish interval includes server setup and fixture preparation. Individual request clocks include processing the text input. The aggregate comparisons sum the requested intervals within each launch before dividing times for matched pairs. Each request is counted once in its group. Separate medians for the two arms can disagree with the median of paired ratios.

## Why the first runs were rejected

The first [mapped](rejected/rows456-scores-mapped.log) and [repacked](rejected/rows456-scores-repack.log) runs completed their fixed checker phase. Their server guard then rejected both launches before the first request. The four-worker launcher checked the intended pool successfully, but the inherited request helper still compared the client with its original three-worker batch settings, including mask 0x15. Version 2 applies the four-worker batch settings and CPU list for the duration of the experiment. The checks themselves stay enabled. Both complete score runs were repeated. The rejected attempts contribute no model timings.

The original invocation for each layout was the following. Its output path and repository location identify the historical run. Use the replay directions below to test the corrected version.

~~~bash
taskset -c 0-4 python3 -BuS local-runs/rows4-verify56/run.py \
    --repo local-runs/index-check/rows456 --bin-dir build/rows456 \
    --weights "$layout" --scores --out "local-runs/mx18/rows456-scores-$layout.json" \
    > "local-runs/mx18/rows456-scores-$layout.log" 2>&1
~~~

[The rejection check](rejected.py) reconstructs the original runner, settings and source manifest by hash. It compares the fixed-checker console lines to both successful v2 runs. To inspect the old program, pass `--restore` and a new directory inside the repository.

## Offline verification

From the repository root with Python 3.11 or later, run the following. These commands require no model and launch no native tools. The audit checks exact server score rows, the upstream replay hashes, settings, proof links, transcripts and timing arithmetic. Hashes allow checks within these records. Observing model execution requires a fresh run.

~~~bash
d=results/desktop/granite-routing/four/model
python3 -BS "$d/archive.py"
python3 -BS "$d/derive.py"
python3 -BS "$d/rejected.py"
python3 -BS "$d/test_study.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

Use `--complete` with the archive checker to require both original eight-pair timing records. To append incoming original timing records, use `--add` with the JSON filenames and keep their matching logs in the same directory. The importer rejects any replacement of an existing record.

## Repeat with a fresh build

Use GCC 14.2 on Linux x86-64 with AVX-512 VNNI available, logical CPUs 0–4, and the [desktop build dependencies](../../../../../DESKTOP.md#linux-x86-64). Use a separate source export. The [source manifest](sources.json) fingerprints the author's unified diff and both resulting files. The published Git patch includes Git headers. The archive checker verifies its decompressed digest separately.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/granite-routing/four/model"
work=$(mktemp -d)
src="$work/src"
mkdir "$src" "$work/out"
git archive 484f61f13853a4ad112cc0318195fb1ca44feac3c8ae81b9c611f03ea8e03b6d \
    scripts src/desktop tests | tar -x -C "$src"
gzip -dc "$d/../candidate.patch.gz" | patch -d "$src" -p1
python3 -BS "$d/archive.py" --source "$src"
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git "$src/.deps/llama.cpp"
for kind in candidate upstream
do
    ref=OFF
    if [[ "$kind" == upstream ]]; then ref=ON; fi
    cmake -S "$src/src/desktop" -B "$work/$kind" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DLLMCPU_REFERENCE_ONLY="$ref"
    cmake --build "$work/$kind" --target check-desktop-logits --parallel 3
done
cmake --build "$work/candidate" --target llama-server --parallel 3
python3 "$src/scripts/fetch_desktop.py" granite-moe
~~~

Use the same shell for the next commands. Run one model process at a time. Keep new proof and timing reports together because executable hashes can change on a new build. A custom short control must use `--short` in both phases with a separate directory.

~~~bash
run=(taskset -c 0-4 python3 -BuS "$d/run.py" --repo "$src"
     --bin-dir "$work/candidate/bin" --reference-dir "$work/upstream/bin")
for layout in mapped repack
do
    proof="$work/out/rows456-v2-scores-$layout"
    timing="$work/out/rows456-v2-time-$layout"
    "${run[@]}" --weights "$layout" --scores --out "$proof.json" > "$proof.log" 2>&1
    python3 -BS "$d/study.py" "$proof.json"
    "${run[@]}" --weights "$layout" --proof "$proof.json" --rounds 8 \
        --out "$timing.json" > "$timing.log" 2>&1
    python3 -BS "$d/study.py" "$timing.json" --proof "$proof.json"
done
~~~
