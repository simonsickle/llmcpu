# One-token suffix lookup on GPT-OSS 20B

[Verified requests](findings.md) · [Recorded build](build.json) · [Per-pair measurements](manifest.json) · [Fixed-input control](../model/README.md)

This experiment issues live HTTP completions on one mapped [GPT-OSS 20B](../../mxfp4.md) model with three CPU workers. A suffix match proposes at most one token after the current greedy winner. The target scores both inputs in one ordered pass. It accepts the guess only when the matching greedy step selects that ID. A miss discards the second score vector and continues from the corrected history. The database pilot accepted all four proposals, reducing ten target calls to six, including prefill. Each arm matched the same 2,010,880 committed FP32 scores. The pilot uses extensive diagnostics, so its clocks give no estimate of a speedup.

## What varies

The ordinary scheduler divides each expert independently. A [private link wrapper](verify.cpp) allows all three workers to draw fixed-width strips of output rows from a global queue during ordered two-input verification. It delegates each choice first to the [production selector](../../../../src/desktop/matrix.cpp). To override that choice the graph must have two inputs, a committed prefix, verification flags 15, no custom KV splits or selection and a default request of zero rows. The ordinary `LLMCPU_MX_STRIP` override would change unrelated calls and remains unset.

| Arm | Proposals | MXFP4 queue for verified pairs |
| --- | --- | --- |
| direct | None | No pairs |
| 0 | Suffix match | Normal per-expert scheduling |
| 64 | Suffix match | 45 strips of 64 rows per active expert |
| 160 | Suffix match | 18 strips of 160 rows per active expert |
| 480 | Suffix match | 6 strips of 480 rows per active expert |

The lookup compares suffixes of 3–32 IDs using the prompt and committed history. Each request sees its raw text. Neither a draft model nor an answer file supplies proposals. The database case exercises a 32-token prompt. Weather has many repeated fragments. Merge exercises discarded guesses. The cases were selected using previously published answers and cannot establish a typical acceptance rate.

Each arm gets a separate Linux CPU server on an AMD EPYC 9V74 VM. Mapping uses the original 11.28 GiB GGUF with no GPU layers or repacking. Both worker pools have three threads on guest CPUs 0, 2 and 4. The single slot has a 1,024-token context and 256-token microbatches. Temperature is zero, the seed is one, prompt caching is disabled and EOS is ignored to keep output length fixed. Every lookup arm uses ordered verification (`LLMCPU_STABLE=15`). The [route controls](../routes/README.md) show why ordinary two-token batches would change some scores.

## Evidence

The [historical control](../../oss-assistant/raw/control.json) supplies the prompt and output IDs. Its [direct score record](../../oss-assistant/raw/proof.json) supplies full-row SHA-256 digests for the target before sampling. A scoring launch checks every rendered input and every delivered token. The [auditor](audit.py) independently reconstructs the suffix offers, expected score positions and next-token decisions. At a rejected guess the direct reference has no corresponding second vector. In that case the auditor requires every candidate to reproduce the ordinary lookup arm’s wrong input, position and discarded score digest. Subsequent committed positions must still match direct generation. The text digest covers concatenated completion pieces within this study. No factual quality claim is made.

A proof-only hook records each input. Across the model’s 24 layers, three projections and three workers, the wrapped selector receives 216 calls per target graph. The proof checks the return on each and reports one line per graph. After the input width, the fields give the starting position, verification token count, flags, original and selected strip widths, calls at full input width and calls after a final-layer gather. The 32-token prompt keeps 128-row strips for 207 calls. Its nine final calls have one input and retain zero. Shorter prompts start with zero. Verification consumes both outputs for all layers and has 216 calls at width two. A separate two-zero rollback probe at startup has no committed prefix and also gathers only the last position. The hook checks selector decisions. It does not count tickets acquired or panels prepared.

**Rejected first run.** The [first wrapper](initial/verify.cpp) required all 216 calls to have the same input width. It [stopped](initial/rejection.json) during the first database prompt, before receiving an answer. The [initial link receipt](initial/build.json) identifies its binaries. A new wrapper enforces both portions of the actual prompt and rollback graphs. The relink used a later server build with the optional prefix cache disabled. The four CPU archives and the projection and suffix logic agree with the earlier build by hash. Only complete runs on this new link enter the results.

**Timings.** Each timing record names its score proof by a digest of the complete original JSON. Both arms must have passed that exact workload. The request timer starts just before opening the completion stream and stops after consuming it. First token means arrival of the first ID. Subtracting that interval from total time gives the post-first interval. Tokenization preflight and process setup remain outside the clock. The file digest check and prior runs can warm the page cache. Score hashing, input tracing, selector recording and their mutex are disabled for timing. Delivery, verification markers, arm settings, response bytes and proposal counts remain checked. Four pairs launch in AB, BA, BA, AB order. Every ratio divides the baseline time by the trial time for that pair. Comparing direct with lookup includes the proposal policy. Comparing zero with a positive width isolates a scheduling change within lookup.

## Verify the archive offline

Use Python 3.11 or later from the repository root. These commands require neither model files nor native binaries. The archive replays console transcript generation, the retained rejection, score digests and timing arithmetic. A fresh model run is needed to regenerate floating-point vectors or observe the compiled dispatch.

~~~bash
d=results/desktop/mxfp4-tickets/requests
python3 -BS "$d/archive.py"
python3 -BS "$d/test_archive.py"
python3 -BS "$d/test_audit.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

Use `archive.py --complete` to require the pilot and all three full-length score checks. To add original recordings from the measured build, supply `--import-dir DIR` with matching JSON/log pairs, or `--add` followed by the exact JSON paths. Existing pairs must be unchanged. The controls use original JSON bytes and cannot accept reformatted replacements.

## Replay on a new local build

Use x86-64 Linux, AVX-512 VNNI, CPUs 0, 2 and 4 available to the process, GNU C++17 with GNU ld wrapping, and the [desktop build prerequisites](../../../../DESKTOP.md#linux-x86-64). The measurements used GCC 14.2. The release revision below contains the six source versions used for the new server. The launcher checks each pinned input. The build writes an independent, local `build.json` from the linker’s inputs and outputs. Keep the published receipt intact.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/mxfp4-tickets/requests"
work=$(mktemp -d)
mkdir "$work/src" "$work/probe" "$work/measurements"
rev=25e0f88b508669a231b210d15ce470ad8233fef2c20b171c51ac450b29036178
git archive "$rev" src/desktop scripts tests results/desktop/oss-assistant/raw | tar -x -C "$work/src"
cp "$d"/{verify.cpp,build.sh,bind.py,run.py,audit.py,test_audit.py} "$work/probe/"
cd "$work/src"
export JOBS=3 OPENBLAS_NUM_THREADS=1
bash scripts/build_desktop.sh
python3 scripts/fetch_desktop.py gpt-oss-20b
bash "$work/probe/build.sh" build/mxexact54-v2
run=(taskset -c 0,2,4 python3 -BuS "$work/probe/run.py" --repo . --bin-dir build/mxexact54-v2)
audit=(python3 -BS "$work/probe/audit.py" --repo .)
out="$work/measurements/mxexact54-v2"
"${run[@]}" database --steps 10 --scores --widths 64 --out "$out-smoke.json"
"${audit[@]}" "$out-smoke.json"
for task in weather database merge
do
  "${run[@]}" "$task" --scores --widths 64 160 480 --out "$out-scores-$task.json"
  "${audit[@]}" "$out-scores-$task.json"
done
~~~

For paired comparisons, reuse the same build, shell and original local proof. Each repetition needs new output paths. Keep other CPU work off the host while timing.

~~~bash
proof="$out-scores-weather.json"
for rows in 64 480
do
  file="$out-time-$rows-weather.json"
  "${run[@]}" weather --proof "$proof" --baseline 0 --trial "$rows" --pairs 4 --out "$file"
  "${audit[@]}" "$file" --proof "$proof"
done
~~~

The local checker accepts its own build receipt. The historical publication importer pins the measured link and rejects local substitutions.
