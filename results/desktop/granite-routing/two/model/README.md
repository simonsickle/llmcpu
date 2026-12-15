# Two CPU workers on Granite 1B A400M

[Results](summary.md) · [Original measurements](raw/) · [Native checks](../native/README.md) · [Source patch](../candidate.patch.gz) · [Four-worker comparison](../../four/model/README.md)

On a single generated token, Granite routes work to eight of 32 experts. The candidate sorts those eight experts by ID and assigns four complete experts to each worker. It reads and writes the original ranks. Both arms use the same Linux server, CPU count and AVX-512 VNNI instructions. The only requested difference is `LLMCPU_GRANITE_ROWS=1` in the rows arm. The prior arm uses the regular scheduler with the setting absent.

Each weight layout passed an independent full-score check with two CPU workers. The server arms agreed on all 192 output IDs, all 9,437,760 score values by full-row digest and all five text digests. The comparison across layouts answers a different question. The disabled controls differed on 47 of 64 generated IDs with the short prompt. With 128 and 509 input tokens, the IDs matched across layouts while every score digest differed. A digest mismatch does not quantify the numerical difference.

## When the option helped

In the [eight paired rounds](summary.md) with mapped weights, the full five-request sequence ran 1.086× as fast. After subtracting each request's time to first token the paired ratio rose to 1.199×. Both intervals improved in all eight pairs. On the warm 15-token prompt with 64 output tokens, the median request time fell from 1,286 to 1,040 ms. On a fresh server, however, median first-token latency rose from 133 to 148 ms. Server setup is outside request time.

With repacked weights, the full sequence ran 1.072× as fast with seven wins. Generation after the first token ran 1.060× as fast. In the 128-token case the request ratio was 0.993× and the after-first ratio was 0.967×. Compare layouts separately.

The [opposite-order check](balanced/summary.md) matches pairs from the first and second halves by request order. All four combined five-request comparisons improved on each layout. Those are the same samples grouped differently. The [user guide](../../../../../DESKTOP.md#granite-on-two-avx-512-workers) explains how to try this schedule.

The [local confirmation tool](../../confirm/summary.md) tested a different workload. It allowed both CPUs for each worker and used three warm requests, each with a 32-token reply. The overall ratios there were just 1.014× mapped and 1.019× repacked. Neither met the tool's threshold. Both workload and placement changed between studies, so the difference cannot be attributed to either alone.

## Controls and coverage

The [standard Linux build](rebuild/README.md) repeated the score and placement checks independently from the timed build.

- The model is Granite 3.0 1B A400M Instruct Q4_K_M, 821,845,024 bytes. One server has a single 4,096-token slot, 256-token microbatches and no GPU layers. No speculative decoding, prompt cache or startup warm-up is enabled. Greedy requests use seed one, ignore EOS and return exact-length token streams. Each request includes tokenization of the [query-log text](../../../../../scripts/bench_desktop.py).
- The host is an AMD EPYC 9V74 Linux VM. Parent processes run on logical CPUs 0 and 2. Both server pools request two workers, mask `0x5` and strict placement. The runner checks both sets of actual launch arguments and the prompt configuration. After the requests it checks the Linux task affinity sets for singletons 0 and 2, with the coordinator on 2. Identically configured pools may share workers. These observations do not reveal physical host cores or time spent descheduled.
- The independent [b13171 checker](../../../../../tests/desktop_logits.cpp), optimized checker with scheduling off and the same checker with it on process the same 456 positions. The runner checks matching SHA-256 over 22,414,680 FP32 values per arm, input IDs and raw winners. All fixed checkers receive two generation and two prompt workers and inherit the two-CPU process mask. The scheduled checker and server must both emit the Q4_K or Q4_Kx8 and Q6_K Granite markers. The disabled arms must emit neither.
- Each live score arm covers five completions. A first 15 × 32 request precedes warm requests of 15 × 32, 15 × 64, 128 × 32 and 509 × 32. These dimensions give prompt length and generated length in tokens. The 509-token prompt crosses a microbatch boundary. The first server request can already benefit from OS file caching. The [delivery checks](../../../repacked-q4/requests/run.py) compare streamed IDs to the server trace and the [score checks](../../../batching/prefix-blocks/run.py) bind each vector to its slot and position. Each row has 49,155 values.
- Upstream continuation replay uses masks `0x5` for both two-worker pools. This checker supports strict placement only for the prompt pool. It emits all rows after the initial prompt prediction. Across the 15 × 64, 128 × 32 and 509 × 32 histories, the 125 continuation rows give 6,144,375 comparisons per layout. All raw winners agree with the delivered next IDs. The longer 15-token case covers the shorter ones through exact prefix checks. Each first prediction is checked across the two server arms. These overlapping checks should be reported separately.

## Timing and order

The score record for each layout precedes its timing record. The exact proof digest, executable hashes and helper identities must match. A timed launch omits score hashing. It retains output IDs, text hashes, proposal and cache checks, kernel markers and affinity checks. Every round compares two new server processes. With A denoting prior and B denoting rows, the eight rounds use AB, BA, BA, AB, BA, AB, AB and BA. The second half reverses which server goes first for each prompt order.

| Rounds | First warm request | Second | Third | Fourth |
| --- | --- | --- | --- | --- |
| 1 and 5 | 15 × 32 | 15 × 64 | 509 × 32 | 128 × 32 |
| 2 and 6 | 15 × 64 | 128 × 32 | 15 × 32 | 509 × 32 |
| 3 and 7 | 128 × 32 | 509 × 32 | 15 × 64 | 15 × 32 |
| 4 and 8 | 509 × 32 | 15 × 32 | 128 × 32 | 15 × 64 |

Every warm request visits each position twice, once under each launch order. Every ordered adjacency occurs once per half. The [sample table](positions.csv) carries one row per measured round, request and metric. Position zero denotes the first request. The remaining positions run from one to four. The two observations in each warm position test order sensitivity and provide little evidence by themselves. The auditor reconstructs both the schedule and every ratio from the original launch records. With only score proofs, the CSV contains just its header.

First-token time ends on the first streamed ID. After-first time extends from that ID through stream completion. P95 gap is the nearest-rank 95th percentile of adjacent ID intervals. Request time excludes process setup. Launch through finish includes setup and fixture preparation. Ratios divide prior seconds by rows seconds within a round. Medians of each arm and of paired ratios are calculated separately. Aggregate comparisons sum the indicated request intervals within each launch, then pair those sums. A ratio above one favors rows.

## Verify the recordings offline

Use Python 3.11 or later from the repository root. The [auditor](archive.py) verifies proof identity, console transcripts, delivery, clock and affinity checks, schedule, paired ratios, input files and generated tables. No model or executable is needed.

~~~bash
d=results/desktop/granite-routing/two/model
python3 -BS "$d/archive.py"
python3 -BS "$d/test_study.py"
python3 -BS "$d/test_archive.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

Use `--complete` to require eight paired rounds for both layouts. Use `--add` with measured JSON paths and matching same-stem logs to extend this archive. The importer requires both original score proofs and rejects changed replacements. A local replay with different executable hashes uses `--fresh` and separate files.

## Reproduce on the measured source

The [source descriptor](sources.json) identifies the four-worker source tree used to author the patch, the original patch hash and both source transformations. Public revision `943d59d` contains the same two preimages. The distributed Git patch SHA-256 after decompression is `861d8a462abeeb552c5e86460a123a20783441bc5988f76608d0a2407cda210d`. The checker verifies both measured postimages. Use Linux x86-64, GCC 14.2, AVX-512 VNNI, CPUs 0 and 2 and the [desktop build tools](../../../../../DESKTOP.md#linux-x86-64). The commands use a disposable directory and the existing archive in the current checkout.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/granite-routing/two/model"
work=$(mktemp -d)
src="$work/src"
mkdir "$src" "$work/out"
git archive 943d59d93bc55e9f8ad86af57efa8b37784a4c678b7bdd4752187e0ff105ff3e \
    scripts src/desktop tests | tar -x -C "$src"
gzip -dc "$d/../candidate.patch.gz" | patch -d "$src" -p1
python3 -BS "$d/archive.py" --source "$src"
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git "$src/.deps/llama.cpp"
for kind in candidate upstream
do
    ref=OFF
    if [[ "$kind" == upstream ]]
    then ref=ON
    fi
    cmake -S "$src/src/desktop" -B "$work/$kind" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DLLMCPU_REFERENCE_ONLY="$ref"
    cmake --build "$work/$kind" --target check-desktop-logits --parallel 3
done
cmake --build "$work/candidate" --target llama-server --parallel 3
python3 "$src/scripts/fetch_desktop.py" granite-moe
~~~

Run the following commands in the same shell. Reserve the worker CPUs for one launch at a time. Use a fresh output directory for each study.

~~~bash
run=(taskset -c 0,2 python3 -BuS "$d/run.py" --repo "$src"
     --bin-dir "$work/candidate/bin" --reference-dir "$work/upstream/bin")
for layout in mapped repack
do
    proof="$work/out/rows257-scores-$layout"
    timing="$work/out/rows257-time-$layout"
    "${run[@]}" --weights "$layout" --scores --out "$proof.json" > "$proof.log" 2>&1
    python3 -BS "$d/study.py" "$proof.json"
    "${run[@]}" --weights "$layout" --proof "$proof.json" --rounds 8 \
        --out "$timing.json" > "$timing.log" 2>&1
    python3 -BS "$d/study.py" "$timing.json" --proof "$proof.json"
done
python3 -BS "$d/archive.py" --source "$src" --complete --fresh "$work/out/"*.json
~~~
