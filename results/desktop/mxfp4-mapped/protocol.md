# Full-model CPU protocol

These checks use Linux x86-64, Python 3.11 or later, AVX-512 VNNI and the [pinned GPT-OSS 20B GGUF](../../../scripts/fetch_desktop.py). The trial machine had a 16 GiB memory limit. Stop other processes using this model and run each command separately. A model file lock excludes cooperating copies of this harness. It does not control unrelated readers.

## Build

Start from an isolated copy of llmcpu revision `800ef181599e6076f84b055275e0b6ebe4d3acce5fd5228023848c9ae5fc96da`, titled “Enable ordered Qwen2.5 1.5B CPU queues and validate both weight layouts against single requests”. Follow the [graph build instructions](graphs/README.md#rebuild-and-run-without-model-files), including the pinned b13171 checkout and the [candidate patch](graphs/candidate.patch). Use the [build manifest](graphs/build.json) to confirm the relevant source revisions. Building on a different machine can produce different binary digests.

The independent checker uses the original b13171 backend with matching AVX2 compilation settings. Use the [repository build instructions](../mxfp4.md#reproduce) to obtain it. With `SRC` set to the isolated source copy, start here and set the following paths. These shell arrays require Bash.

~~~bash
set -eu
STUDY=$PWD
cd "$SRC"
SRC=$PWD
BIN=$SRC/build/mxfp4-mapped/bin
REF=$SRC/build/upstream/bin
cmake -S src/desktop -B build/upstream -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLMCPU_REFERENCE_ONLY=ON
cmake --build build/upstream --target check-desktop-logits --parallel 3
OUT=$SRC/local-runs/mxfp4-checked
mkdir -p "$OUT"
run=(taskset -c 0,2,4 python3 -BuS "$STUDY/run.py" --repo "$SRC" --bin-dir "$BIN" --reference-dir "$REF")
checks=(--step "$OUT/step.json" --full "$OUT/full.json")
"${run[@]}" step --out "$OUT/step.json"
"${run[@]}" full --also-packed --out "$OUT/full.json"
python3 -BS "$STUDY/audit.py" "${checks[@]}"
~~~

Use three distinct logical CPUs available to your process. All reports in one study must use the same CPU assignment, host, model and executable identities. The [manifest](manifest.json) contains the commands under the archived filenames. Every run requires a fresh output path and a fresh companion `.rows` launch journal. A stopped attempt is never resumed by adding new measurements to its journal.

The score runs used the second checker protocol. [Its helper file fingerprints](rejected/v2.json) identify that version. The published runner preserves the score logic and adds the explicit startup controls for server timing. The failed diagnostic predates those controls. The [first attempt](rejected/first-log.json) used the earlier graph-count assumption.

## Checks before timing

* The ordinary mapped check disables repacking. The experimental check requests the existing CPU_REPACK layout and sets `LLMCPU_STOCK=0` and `LLMCPU_MX_MAPPED=1`. Neither arm downloads data or makes another persistent copy of the model. The ordinary packed negative control leaves that final flag unset.
* The harness rejects unexpected CPU allocations, unsupported kernel paths, missing markers, masked fallbacks and changes to executable or model identity. The graph-level probe enables `LLMCPU_TEST_MX_MAPPED=1`. It expects exactly 24 layers per input batch, each executing two expert projections that share one activation followed by a projection with four distinct activations. Every marker must match the expected input width and appear in order. No standard packed GEMV or packed routed trace may appear on the experimental path.
* The complete fixed-input check covers batches of 1, 3, 4, 7, 8, 17, 32, 128 and 256. Each gets all its output rows. The 32-token prefix of the step check requests just the final output row. It therefore uses 23 layers at width 32 and one layer at width one, followed by 16 full singleton passes. The same last-layer rule applies to the server proof and exact-history replay.
* Each checker exports the input and top token IDs and a vector of 201,088 pre-sampling FP32 scores per requested position. The runner hashes the original bytes per vector and across the entire score stream. The full-input aggregate must match the [published independent result](../avx512/gpt-oss-20b-layouts.json). The step check must use the same first 48 input IDs as the full check.

## Timing and history

With the same variables, run

~~~bash
for n in 32 128; do
    "${run[@]}" time "${checks[@]}" --prompt "$n" --steps 32 --repeats 2 --rounds 4 --out "$OUT/time-$n.json"
    "${run[@]}" history "${checks[@]}" --timing "$OUT/time-$n.json" --out "$OUT/history-$n.json"
    python3 -BS "$STUDY/audit.py" "${checks[@]}" --timing "$OUT/time-$n.json" --history "$OUT/history-$n.json"
done
python3 -BS "$STUDY/journal.py" "$OUT"/*.json
~~~

The timing pass uses the prefix IDs from the complete fixed-input check. It bypasses tokenization and chat rendering. An extra candidate process first proves the exact ordered expert trace on the target request, with the first output token coming from the prompt graph. This extra process is excluded from timing. The timed comparisons disable graph tracing and require the four per-shape dispatch markers in every experimental process. All processes must return matching text hashes and token sequences. Server-side delivery evidence is compared with those tokens independently.

Both arms explicitly set `--no-warmup` and `LLMCPU_STARTUP_PROBE=0`. The server must confirm that it recognized the GPT-OSS cache and skipped the separate two-token rollback test. The [rejected diagnostic](rejected/oss49-time-32.rows) shows the exact unexpected 72 expert operations in the original preflight. It contains no measured pair.

Each measured process starts fresh, warms up with a complete uncached request and then repeats the same work without prompt caching. The pair order alternates. New prompts use a single slot, greedy decoding, no draft and no EOS truncation. Text content is not graded for quality. The independent unit of comparison is a pair of processes. Within-process times for repeated requests are averaged before computing mapped-to-candidate ratios. Repetitions are not extra independent samples. The archived summary includes individual pair ratios, medians, median absolute deviations, win counts and both order medians.

Launch time starts before server creation. Readiness uses the health endpoint. The first request includes possible demand paging. No file pages are explicitly evicted. Reading the model for SHA-256 and running the untimed diagnostic can affect its residency. The page count reported before each launch covers the whole GGUF. Each reply's server read bytes, page faults, RSS and high-water RSS are Linux process samples. The last peak value includes setup and the warmup. RSS can omit other memory charged to the guest. Process time includes setup, all requests and server shutdown.

The history probe uses the same prompt and the first 31 generated IDs from a 32-ID run. It compares the winners for IDs 2 through 32 with the response, and the entire corresponding vocabulary vectors across the three checkers. The initial prompt output is checked by ID in this study. This does not claim that every vocabulary score for the first output was collected during HTTP timing.

## Verify the saved records

Run these commands in the evidence directory. They require no model or build.

~~~bash
python3 -BS report.py
python3 -BS fixtures.py
python3 -BS test_runner.py
python3 -BS journal.py --detached raw/*.json
~~~

The report builder checks each terminal journal hash by reconstructing the exact original record order from the accepted JSON. Before archiving, those reconstructions must match the complete journals byte for byte. The [original rejected controls](rejected/oss49-step.rows) have a separate, incomplete journal because the first harness stopped at a graph-shape mismatch. Its [transcript](rejected/oss49-step.txt) omits Python stack locations. The successful graph proof comes from a fresh launch.
