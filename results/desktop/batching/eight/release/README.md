# Checking an experimental eight-slot CPU server

Both four and eight independent slots matched the single-slot reference across **2,192 positions and 221,526,327 FP32 scores** per policy. The [measurements](summary.md) include repeated workloads and AVX2 controls. The ten score reports establish numerical agreement and graph ownership. They cannot establish a speedup. The build uses this [experimental patch](candidate.patch.gz) on [16acdd0](https://github.com/simonsickle/llmcpu/commit/16acdd0e92cbfbad84db082af128b3660edfa7e621400ada35d5638a1afe9517) with llama.cpp b13171. The [historical pilot](../README.md) additionally tested a four-row cap on eight clients.

| Label in reports | Independent slots | Maximum continuation rows | Server policy |
| --- | ---: | ---: | --- |
| `solo` | 1 | 1 | Default one-slot behavior |
| `exact` | 4 | 4 | Ordered four-slot generation |
| `pool8` | 8 | 8 | Ordered eight-slot generation |

The host is a Linux AMD EPYC 9V74 VM. Both models use the same three CPU workers, with the process and both runtime masks covering guest CPUs 0, 2 and 4. Each client has 256 positions, a separate FP16 KV stream and a budget reserving two spare positions. All three policies use the same repacked checkpoint, greedy decoding, no prompt cache, no draft, no external checkpoints and zero GPU layers. The eight-slot case has 2,048 positions in total, a 2,048-token batch and 256-token microbatches.

## What counts as a match

The [driver](study.py) uses the repository's [HTTP helper](../../../../../tests/slot_replay.py), [natural-stop helper](../../../../../tests/slot_natural.py), [pilot prompts](../replay.py) and [trace parser](../protocol.py). Each policy starts its own server. The client verifies all slot IDs, context sizes, model path and advertised policy. Merely configuring eight slots gives no credit for a wide graph. An actual eight-row graph must produce the eight-row dispatch marker in the fixed-work score check.

* Each prompt is evaluated alone in one call. For generation, only adjacent active slot IDs can share a graph. The score run records every graph's policy, width, first slot, position, prompt and output counts. A grouped call must record ordered projection flags `3` and one row for each consecutive slot.
* Each output records the input position and a SHA-256 over all pre-sampling FP32 vocabulary scores. The first row is the final prompt position. Subsequent rows follow the actual sampled history. The [guard](guard.py) reconstructs assignments from the trace, checks the returned IDs in order per request, checks delivery counters independently and compares every row digest to the single-slot reference. Prompt inputs are bound by ID count and digest. Raw floating-point arrays are recomputed only during a live run.
* The fixed queue immediately replaces a completed request. Its 16 distinct inputs have output caps from 8 through 15, with EOS suppressed so all policies deliver 184 IDs. Eight four-token warm-ups and eight reverse-order reset probes additionally check every slot. Their 64 IDs and score vectors per policy are excluded from the queue counts and timings.
* The supplemental score sweep launches waves of 8, 7, 6 and 5 jobs. It must exercise each width from five through eight. The AVX2 controls disable VNNI and AVX-512 on the same host, require observed quantized AVX2 execution and reject wide instruction markers. The score sweeps provide no timing evidence.
* A second queue sends 16 chat prompts with ordinary EOS and unequal output caps. It verifies early stopping, per-request text digests and a refill while another client is active. On Granite the eight-slot arm used 65 calls compared with 58 at four slots. Different finishing times can leave gaps between active slot IDs and limit grouping.

## Optional command and timing checks

The driver also supports a separate invocation of `scripts/batch_prompts.py` to check byte-for-byte JSON Lines output at 1, 4 and 8 slots. Its 11 requests include Unicode, a repeated prompt, integer and string IDs, implicit line-number IDs and an escaped newline.

A timed report names the exact fixed-queue score file by its SHA-256. The checker requires matching model, CPU settings, source and server hashes and matching prompt and delivered token sequences. Timings omit FP32 hashing. ID tracing and the greedy sampler stay enabled across all three controls. The timed interval starts when the concurrent HTTP clients leave a common barrier and ends at the last completed response. It excludes server initialization, tokenization, warm-ups, metric reads and reset probes. A live HTTP refill requires a replacement's first token before another previously generating client emits its last token.

Each rotation changes the starting prompt. All three controls use the same rotated input order. Three rotations place each control in every launch position once. Six rotations additionally cover every permutation. Faster throughput for a queue can coexist with longer individual waits. Interpret any timing results together with first-token times, finish times and launch-order splits.

## Verify the original captures

The [build manifest](build.json) pins the staged patch, candidate tree, executable, test code and [build receipts](build/). The [capture index](captures.json) binds each original JSON file to its console transcript, invocation and score proof. The [raw files](raw/) are lossless gzip copies. Use Python 3.11 or later from the repository root. These checks use neither weights nor a running server.

~~~bash
d=results/desktop/batching/eight/release
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/bundle.py" --scores
python3 -BS "$d/test_study.py"
python3 -BS "$d/test_bundle.py"
~~~

## Repeat on Linux

Use a Linux x86-64 machine with AVX-512 VNNI and CPUs 0, 2 and 4 available. The original server was built with GNU C++ 14.2. Follow the [desktop setup](../../../../../DESKTOP.md#linux-x86-64). The commands below export the exact candidate into a temporary directory and leave the current checkout unchanged. The driver stays in this report directory so it can read the historical helpers. It uses the exported runtime scripts, server and model files. Rebuilding can change binary digests. Use `study.py check` for new captures.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/eight/release"
base=16acdd0e92cbfbad84db082af128b3660edfa7e621400ada35d5638a1afe9517
work=$(mktemp -d)
src="$work/source"
out="$work/reports"
mkdir "$src" "$out"
git archive "$base" scripts src/desktop tests | tar -x -C "$src"
python3 -BS "$d/bundle.py" --base "$src"
cd "$src"
gunzip -c "$d/candidate.patch.gz" | git apply -
python3 -BS "$d/bundle.py" --source "$src"
JOBS=3 bash scripts/build_desktop.sh
c++ -std=c++17 -Wall -Wextra -Werror tests/slot_windows.cpp -o "$work/check-windows"
"$work/check-windows"
for model in qwen3-0.6b granite-moe
do
    python3 scripts/fetch_desktop.py "$model"
    run=(taskset -c 0,2,4 python3 -BuS "$d/study.py" run "$model" --repo "$src" --binary "$src/build/linux/bin/llama-server")
    for scenario in queue widths natural
    do
        "${run[@]}" --scenario "$scenario" --scores --out "$out/$model-$scenario.json"
    done
    for scenario in queue widths
    do
        "${run[@]}" --scenario "$scenario" --avx2 --scores --out "$out/$model-$scenario-avx2.json"
    done
    "${run[@]}" --scenario cli --out "$out/$model-cli.json"
    "${run[@]}" --scenario queue --proof "$out/$model-queue.json" --rounds 6 --out "$out/$model-time.json"
    python3 -BS "$d/study.py" check "$out/$model-time.json" --proof "$out/$model-queue.json" --repo "$src"
done
~~~

The commands include both width sweeps and optional command and timing runs. The [index](captures.json) records the actual diagnostics and rotation counts for each archived report. Full-score checks and CLI comparisons are independent of the timed queue.

## Extending this exact build's archive

Use `bundle.py --add` with the original JSON files from this executable and a same-stem `.log` beside each one. The importer refuses replacement records and verifies the complete console transcript before saving a lossless compressed copy. The archived fixed-length score proof for each model must already be present before adding timings. A timing report binds its proof's exact JSON bytes. After adding the optional CLI and timing files, run `python3 -BS "$d/bundle.py" --complete --table --seal` from the repository root to validate all records, regenerate the tables and refresh the checksums.
