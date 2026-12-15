# Granite expert rows on a CPU server

[Results](summary.md) · [Native checks](../native/README.md) · [Git patch](../candidate.patch.gz)

The released setting is [`LLMCPU_GRANITE_ROWS=1`](../../../../DESKTOP.md#granite-on-three-avx-512-workers). It is off by default. Warm mapped requests won five of eight comparisons at each length. The strongest matched result came after the first token on the 128-input, 32-output workload, with 1.198× median speedup and eight wins. On fresh requests, the first-token ratio was 0.984× mapped and 0.967× repacked. The [independent rebuild](rebuild/README.md) rechecks score and delivery consistency separately from performance.

The candidate divides eight selected experts across three CPU workers in groups of 16 output rows. The [earlier in-process study](../README.md) used a link wrapper. Here one patched server handles actual requests, with the new schedule off (`prior`) or on (`rows`). It loads Granite 3.0 1B A400M Instruct Q4_K_M from one 821,845,024-byte GGUF. The Linux VM has an AMD EPYC 9V74 CPU with AVX-512 VNNI. Each process is restricted to guest CPUs 0, 2 and 4.

**Compare within the same layout.** Every candidate run reproduced its own control's IDs, completion text and full score-row hashes. Changing from mapped to repacked weights changed 47 of 64 generated IDs on the 15-token prompt even with the candidate off. On the 128-token prompt the two layouts returned the same IDs but different FP32 score vectors.

To summarize the mixed workload, sum the three warm `wall_ms` values within each launch, divide the prior sum by the new sum within each round and take the median. This gives 1.060× on mapped weights (5/8 wins) and 1.014× on repacked weights (4/8 wins). A median of mixed-workload ratios need not lie between the medians for individual requests. In particular, the repacked 128-input request favored the new schedule by paired ratio even though the separate median times rose from 697 to 714 ms.

## How the controls work

- The original [456-position checker](../../../../scripts/bench_avx512.py) covers chunks of 1, 3, 4, 7, 8, 17, 32, 128 and 256 tokens. It compares input IDs, greedy winners and a continuous SHA-256 over 22,414,680 FP32 values per layout. Each [proof](raw/) includes an independent b13171 checker and both candidate settings. Both optimized arms use the same checker executable. A candidate must log its Q4_K or Q4_Kx8 schedule and Q6_K schedule. Both arms must show the expected AVX-512 products.
- The [request runner](../../repacked-q4/requests/run.py) starts a separate server for each arm. It uses one slot, 4,096 context positions, 3 decode and 3 prompt workers, no GPU layers, no startup warm-up, no checkpointing and no speculative proposals. Each request disables prompt caching, streams a greedy response at temperature zero with seed one and ignores EOS for equal work. Text comes from the [public query-log fixture](../../../../scripts/bench_desktop.py). Timed requests include tokenization.
- During the score proof, each arm emits a full 49,155-value FP32 digest at each pre-sampling position. The [slot trace checker](../../batching/prefix-blocks/run.py) requires the exact input view, position, prompt flag, vocabulary width and corresponding delivery in order. The four requests total 160 outputs per arm. The checks require identical output IDs and text digests for repeated requests. Every delivered ID must equal the corresponding stream ID.
- As a second model comparison, the independent upstream checker consumes the actual prompt IDs and the first 63 or 31 outputs of the two longest histories. Replaying one token at a time compares the 94 resulting next-token vectors with the live server. The 15-token × 64 history covers both shorter 15-token × 32 requests by exact prefix agreement. All 94 raw upstream winners matched the sampled IDs. The checker emits scores only after the supplied prefix, so the first output of each live request has the two-server comparison alone.
- The fixed checker, server and continuation counts overlap. They describe different checks and should not be added as distinct model predictions. Only hashes and token IDs are retained. Reproducing the float arrays requires another model run.

## Timing

A timing report requires a successful same-layout proof with the same settings, source and binary hashes. The server retains ID delivery traces and turns off score hashing. Each round runs both arms, alternating launch order in AB, BA, BA, AB groups. The first uncached request on a fresh server is always 15 input tokens and 32 output tokens. It is called `cold15x32`. No OS cache eviction is performed. The GGUF is hashed before the sequence. Startup includes preparing the model, and launch-through-finish also includes preparing the first text fixture.

Each server then runs three warm, uncached requests in the same order as its paired server. The [published rotation and timing arithmetic](../../repacked-q4/requests/audit.py) cover 15 × 32, 15 × 64 and 128 × 32. Request time runs through the end of the stream. Time after first subtracts the first-token interval from request time. A 32-output request has 31 subsequent decode steps. Per-request P95 gaps use the nearest rank of adjacent streamed arrivals. Coalesced arrivals may have zero gaps.

## Verify saved results offline

Python 3.11 or newer is sufficient. The [archive checker](archive.py) verifies the Git patch digest, source dependencies, original proof bytes, score coverage, complete transcripts, launch order, delivery, proof links, clocks and summary arithmetic. The negative tests use in-memory fixtures only.

~~~bash
d=results/desktop/granite-routing/model
python3 -BS "$d/archive.py"
python3 -BS "$d/test_study.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

Add `--complete` to require both original eight-pair timing reports. Use `--add` only for additional original captures with same-stem console logs. The importer refuses modified replacements. A fresh local replay uses `study.py` instead.

## Reproduce with a separate build

Run from the repository root with a GNU-compatible Linux x86-64 toolchain and the [desktop build prerequisites](../../../../DESKTOP.md#linux-x86-64). The recorded compiler was GCC 14.2. The author patch SHA in the JSON identifies the original unified diff. The [downloadable Git diff](../candidate.patch.gz) includes Git headers and orders files separately. The source check confirms both applied files and the scripts by content.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/granite-routing/model"
work=$(mktemp -d)
src="$work/src"
mkdir "$src" "$work/out"
git archive 25e0f88b508669a231b210d15ce470ad8233fef2c20b171c51ac450b29036178 \
    scripts src/desktop tests | tar -x -C "$src"
gzip -dc "$d/../candidate.patch.gz" | patch -d "$src" -p1
python3 -BS "$d/archive.py" --source "$src"
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git "$src/.deps/llama.cpp"
for kind in candidate upstream
do
    ref=OFF
    if [[ $kind == upstream ]]; then ref=ON; fi
    cmake -S "$src/src/desktop" -B "$work/$kind" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DLLMCPU_REFERENCE_ONLY="$ref"
    cmake --build "$work/$kind" --target check-desktop-logits --parallel 3
done
cmake --build "$work/candidate" --target llama-server --parallel 3
python3 "$src/scripts/fetch_desktop.py" granite-moe
~~~

Keep the same shell for the next commands. Run the two layouts serially. Each output path must be new. A new executable can have a different digest, so pair each new timing with its own proof.

~~~bash
run=(taskset -c 0,2,4 python3 -BuS "$d/run.py" --repo "$src"
     --bin-dir "$work/candidate/bin" --reference-dir "$work/upstream/bin")
for layout in mapped repack
do
    proof="$work/out/rows55-scores-$layout"
    timing="$work/out/rows55-time-$layout"
    "${run[@]}" --weights "$layout" --scores --out "$proof.json" >"$proof.log" 2>&1
    python3 -BS "$d/study.py" "$proof.json"
    "${run[@]}" --weights "$layout" --proof "$proof.json" --rounds 8 \
        --out "$timing.json" >"$timing.log" 2>&1
    python3 -BS "$d/study.py" "$timing.json" --proof "$proof.json"
done
~~~
