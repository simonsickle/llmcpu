# Mapped Granite expert fusion on the CPU server

This test asks whether keeping one selected expert on one worker through gate, up, SwiGLU and down makes a whole request faster. It uses the same mapped Granite 3.0 1B A400M Instruct Q4_K_M file, one CPU server at a time and one fixed affinity per worker count. The [graph experiment](../README.md) measures a different part of inference.

## Controls

The baseline sets `LLMCPU_GRANITE_ROWS=1` and explicitly disables fusion with `LLMCPU_GRANITE_PIPE=0`. The candidate also uses the rows schedule and sets `LLMCPU_GRANITE_PIPE=1`. The separate default control leaves both absent and supplies score evidence only. Each launch starts from the same executable on Linux. The driver verifies the final server command and kernel settings after the launcher has installed its options. It checks strict affinity for both pools, the coordinator's final CPU and the set of observed singleton placements. The two workers use CPUs 0 and 2. Four workers use CPUs 0, 1, 2 and 4.

A single slot has 4,096 positions, batch capacity 2,048, microbatch 256, no GPU layers, prompt reuse, context shift, draft, rollback checkpoints, or dummy warm-up. Each prompt uses the existing fixed [text completion workload](../../../repacked-q4/requests/run.py) and local tokenizer. Each request uses greedy decoding, seed 1 and a fixed output length with EOS ignored. The first request on a new server uses 15 prompt IDs and 32 generated IDs. Four more requests use 15×32, 15×64, 128×32 and 509×32. File pages stay under OS control. The GGUF digest check itself can warm pages. The startup measures do not represent a cold disk.

## Score and dispatch evidence

1. The independent b13171 checker and all three arms run nine chunks covering 456 positions. The one-token first chunk is the only one with a singleton feed-forward network because this checker requests all outputs. The candidate must emit exactly 24 detailed layer markers. All 22,414,680 FP32 values, winning IDs and input IDs must match by digest.
2. Each of three server arms runs the five requests with test-only score and detailed layer tracing. The verifier checks all 192 delivered IDs, response text hashes, prompt text and ID histories, slot views and every pre-sampling FP32 row digest. That covers 9,437,760 scores per arm.
3. The verifier also compares every result to the [two-worker](../../two/model/README.md) or [four-worker](../../four/model/README.md) historical mapped control. The older four-worker run used a non-strict mask including CPU 3. Historical clocks do not enter any ratio.
4. The b13171 checker replays each distinct continuation on the exact delivered IDs after processing the original prefix. The longer 15×64 continuation subsumes the two 15×32 requests. Replay covers 125 distinct positions or 6,144,375 FP32 values. First predictions are checked among the three server arms and historical control. Raw argmax differences from sampled IDs are recorded separately.
5. The [diagnostic replay](../fallback/README.md) found that the final projection in layer 23 shares storage with the activation input on this server. An early write by one worker could overwrite data another worker still needs. The existing overlap check keeps the original layer-23 operations. The fixed checker has a different allocation and can fuse all 24 layers on its initial one-token chunk.
6. Across five server requests, the 187 continuation calls must each fuse exactly layers 0 through 22, while all five prompts emit no fusion markers. The first prompt uses the ordinary row schedule on its final token and emits its Q4_K and Q6_K markers once per process. The candidate must report exactly 4,301 fusion events, 2,244 with Q4_K and 2,057 with Q6_K, in addition to the two row markers. The verifier checks every view, ordered layer sequence, score and delivery, then records the hash of the 4,879 lines with a newline after each. Timings disable detailed traces. The candidate then emits just the two row markers followed by one fusion marker per type in first-use order, Q6_K then Q4_K.

## Paired timings

The timing driver requires a successful score report with matching CPU, server, checker, driver, helpers, native source inputs and model. Each process handles five text requests sequentially. The eight process pairs rotate the four warm requests, then repeat each permutation with reversed process order. Each warm task appears twice in each position, once per order. Delivery checks remain enabled. The same output IDs, lengths, delivery digests and text are required throughout.

Each ratio divides the rows-only time by the fused time for the same task in the same pair. Values above one favor fusion. The report includes all eight ratios, their median, wins, both order medians and ratios of sums. Opposite-order ratios sum both observations of each request permutation before dividing. These are the same eight pairs grouped by permutation.

Times in milliseconds include server setup, measured request time to first token, elapsed time after the first token through the end of the stream, and the entire request. The p95 gap is the nearest rank among streamed token intervals in each request. Tokens received together retain equal timestamps. Sequence totals sum measured request times or their post-first-token portions. Launch to end includes setup and gaps between requests, including fixture preparation. Multiple cases share a history pattern on one host, so this test cannot generalize to all prompts or hardware.

## Repeat on Linux

Use a build with the [proposed mapped pipeline patch](../native/README.md), default Release flags and the matching source tree. The two executables must be the normal server and checker from that build. The independent checker defaults to the pinned b13171 build in `build/upstream/bin`. The driver requires the GGUF in the source tree's model location. Run from the llmcpu root with Python 3.11 or newer. The checksums below describe local inputs and do not independently establish what was linked into the executables.

~~~bash
set -euo pipefail
d=results/desktop/granite-routing/pipeline/server
: "${repo:?Set repo to the candidate source tree}"
: "${bin:?Set bin to the matching executable directory}"
dst=$(mktemp -d)
sha=$(sha256sum "$bin/llama-server" | cut -d' ' -f1)
ch=$(sha256sum "$bin/check-desktop-logits" | cut -d' ' -f1)
inputs=(--repo "$repo" --binary "$bin/llama-server" --server-sha "$sha"
        --checker "$bin/check-desktop-logits" --checker-sha "$ch")
LIVE72_REPO="$repo" python3 -BS "$d/test_protocol.py"
python3 -BS "$d/preflight.py" "${inputs[@]}"
for w in 2 4
do
    cpus=0,2
    if [[ "$w" == 4 ]]; then cpus=0,1,2,4; fi
    run=(taskset -c "$cpus" python3 -BuS "$d/serve.py")
    proof="$dst/$w-proof.json"
    clocks="$dst/$w-time.json"
    "${run[@]}" proof "${inputs[@]}" --workers "$w" --out "$proof"
    python3 -BS "$d/serve.py" audit --out "$proof" --server-sha "$sha"
    "${run[@]}" time "${inputs[@]}" --workers "$w" --out "$clocks" --proof "$proof"
    python3 -BS "$d/serve.py" audit --out "$clocks" --proof "$proof" --server-sha "$sha"
done
~~~

The two audit commands only need the JSON files, these scripts and the historical controls in the repository. They check delivery, route evidence, proof linkage and timing arithmetic. Native execution remains necessary to measure a new build.

## Check archived runs

[Measurements](summary.md) list the available worker counts. Each compressed JSON retains the original report byte for byte. Every capture has a matching compressed console transcript and [record of uncompressed SHA-256 digests](captures.json). The archive checker reconstructs both the console output and the summary from the original records.

~~~bash
d=results/desktop/granite-routing/pipeline/server
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/pack.py"
~~~

Add `--complete` to require a score and timing report for both worker counts. The standalone audit examples above accept plain JSON after decompression.
