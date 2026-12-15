# Testing shorter re-evaluation on Qwen3 0.6B

**On eight distinct raw questions, the guarded cut reduced evaluated prompt IDs from 2,256 to 1,344 compared with complete-block reuse.** With the ordinary chat template, the count fell from 2,352 to 1,424. These are reductions of 40.4% and 39.5%. Both runs preserved every sampled token, response byte, finish state and complete FP32 score hash on AVX-512 VNNI and again on restricted AVX2. On the original 8,708-ID directory, the guard stopped at the old boundaries and both reuse policies evaluated 1,540 IDs.

**Exact reproduction includes wrong answers.** On the first chat fixture the model returned a desk-style code to all eight questions, including those asking for cities and teams. Two answers matched the requested field exactly. All eight stopped at EOS. Every raw answer reached the eight-ID limit, and zero matched the field as a complete standalone reply. Some contained the correct value inside extra text. The scores and answers are retained for all three arms.

The ten [score records](summary.md) compare three policies in an isolated Linux build. Each policy covers 568 generated positions and 86,299,648 FP32 values across both dispatch modes, counting repeated controls. The natural runs ask different questions in the same order. The experiment changes how much of the final prompt chunk can be reused. It leaves the arithmetic kernels unchanged.

**Scope.** This patch is an opt-in experiment. The default CLI does not enable it. These score runs contain no elapsed times. Fewer evaluated prompt IDs cannot establish an end-to-end speedup. The [earlier study](../README.md) ruled out extending the same policy to Granite.

## Eligibility

The [candidate patch](candidate.patch.gz) starts with the existing one-slot block guard. Let the shared length exclude the last token of both prompts and all generated tokens. Round it down to 256-token chunks to obtain the ordinary credit. Consider further reuse only when the remaining part of each prompt fits in the same final chunk and both original remainders are on the same side of the 64-query CPU attention threshold.

* For remainders of at least 64, leave 64 or more positions in each prompt.
* For two shorter remainders, leave 16 or more positions in each.
* Reuse the largest additional multiple of 16 within these bounds and the common prompt prefix. Use ordinary block credit when no such cut exists.

The experiment checks the Qwen3 0.6B architecture, 28 layers, mapped Q8_0 matrices, model filename and byte size. The native selector also checks the F16 KV layout, flash attention, 2,048-position context, 256-position microbatch and equal three-worker pools. The launcher checks the entire GGUF and executable by SHA-256. The model selector alone cannot authenticate the file. The [source manifest](candidate.json) pins all four affected files. The [staged patch](receipts/release.patch.gz) came from [this base](https://github.com/simonsickle/llmcpu/commit/a6b57ee70d148c1c404cbe330ff324a19937be417c0c1dbf3dd0848b06928373).

## Controls

| Arm | Server options | Request cache |
|---|---|---|
| Fresh | Both prefix options absent | Off |
| Blocks | `LLMCPU_PREFIX_BLOCKS=1` | On after each seed |
| Partial | Blocks plus `LLMCPU_PREFIX_PARTIAL=qwen3-0.6b` | Same as blocks |

Every arm starts a new server and uses mapped weights, CPU-only execution, guest CPUs 0, 2 and 4, greedy host sampling and seed 1. The [driver](collect.py) checks the executable, GGUF, tokenization, affinity, actual runtime dispatch and slot policy. The partial slot must advertise both `llmcpu_prefix_block=256` and `llmcpu_prefix_partial=16`. AVX2 here is a restriction on the same binary with `LLMCPU_AVX512=0` and `LLMCPU_VNNI=0`. The earlier AVX2 experiment used a separate test build. Each dispatch compares against its own fresh results.

The [offline checker](spec.py) enumerates possible cuts from the prompt IDs independently of the C++ calculation. It checks the recorded common prefix against the prior prompt and the generated IDs that entered the cache, verifies actual cache counts and prompt lengths, and reconstructs the precise slot views, score positions and delivery trace. Each score hash covers a full 151,936-value FP32 vector before sampling. The comparison also checks token IDs, visible text, response length and finish state. Digest equality is evidence on the tested inputs. It does not prove arbitrary prompts are safe.

The quick and edge cases reuse the exact [pilot fixtures](../gate.py) with a three-ID budget and EOS suppressed. The guard decides the actual cut, including on the pilot's deliberately unsafe examples. The offline archive also compares the fresh rows with the earlier executable. The original eight-question directory is a separate no-extra-credit control with eight IDs per request, also with EOS suppressed.

The raw and chat cases use two excerpts of the [fictional directory](../../../../document-alignment/staff.csv) containing the first 13 and 47 records. Four different questions follow each excerpt. All subjects are present. The prompts have natural lengths and no padding, and the shared documents were selected to allow additional reuse. The server tokenizes each prompt in full. Raw requires exact ID subsequences from the earlier directory release. Chat uses the model's ordinary template with reasoning disabled. Both allow EOS and cap the response at eight IDs. The original parity collector imposed no accuracy target. The archive grades the preserved replies separately.

## Practical retrieval and answer checks

The [additional fields control](fields.py) keeps the same eight names, requested columns and input order. It uses single-branch subsets of the fictional data, with 13 employees in the first directory and all 24 in the second. Each record has explicit JSON keys. The questions request one value without quotes or explanation. Chat uses the same reasoning-disabled template and permits up to 12 generated IDs. The altered layout, directory sizes, question wording and budget make this a different workload. Any quality difference between these tasks cannot be assigned to cache reuse.

On both dispatches, the new questions reduced the evaluated prompt count from 1,368 IDs with ordinary reuse to 1,176. All eight reached EOS and two answers matched exactly. On AVX-512 VNNI both desk lookups were correct, all three team replies included the correct value with an unwanted field label, and the city replies returned desk codes. All three policies made the same errors.

The [answer counts](summary.md#exact-answers-on-the-eight-natural-questions) use the original table as the answer key. Exact means the entire visible text equals the requested field. The second count strips only surrounding whitespace. EOS is reported separately. No fuzzy, substring or case-insensitive match counts. Parity remains an independent condition on the full score vectors and actual replies. A parity pass does not imply factual accuracy.

## Verify without a model

Run at the repository root with Python 3.11 or newer. The [archive checker](archive.py) applies both patches in memory to the [pinned native preimages](receipts/preimage.json.gz), replays the score checks, regenerates the exact console transcripts and verifies the table. The source, executable receipt, compressed and expanded report identities appear in [the manifest](manifest.json). A verified rejection records an unsuccessful comparison. Use `--extract` with a fresh folder for the original JSON files, or `--only qpartial66-quick` for a single comparison. The optional `--complete` flag requires all six standard and four restricted profiles.

~~~bash
d=results/desktop/batching/prefix-blocks/partial/qwen
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/archive.py" --complete
for case in quick edges raw chat directory invalid
do
    python3 -BS "$d/test_spec.py" "$case"
done
for case in fields timing reject
do
    python3 -BS "$d/test_fields.py" "$case"
done
~~~

## Rebuild and repeat

The [recorded build](receipts/compile.log.gz) was incremental. The [version](receipts/version.log), [binary SHA-256](receipts/binaries.sha256), [Python suite](receipts/python.log), [original complete-block checks](receipts/blocks.log) and [slot checks](receipts/window.log) identify its environment. A clean build may produce a different binary digest. These commands use the [Linux build prerequisites](../../../../../../DESKTOP.md), a full checkout with the recorded base and available logical CPUs 0, 2 and 4. The additional C++ integer-bound check is a standalone test of this patch.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/prefix-blocks/partial/qwen"
work=$(mktemp -d)
repo="$work/candidate"
mkdir "$repo"
git archive "$(cat "$d/receipts/base")" src scripts tests Makefile | tar -x -C "$repo"
gzip -dc "$d/candidate.patch.gz" > "$work/input.patch"
(cd "$repo" && git apply --check "$work/input.patch" && git apply "$work/input.patch")
python3 -BS "$d/archive.py" --source "$repo"
c++ -std=c++17 -O2 -I"$work" "$d/check_shape.cpp" -o "$work/check-shape"
"$work/check-shape"
(cd "$repo" && bash scripts/build_desktop.sh && python3 scripts/fetch_desktop.py qwen3-0.6b)
server="$repo/build/linux/bin/llama-server"
sha=$(sha256sum "$server" | cut -d' ' -f1)
export TMPDIR=/dev/shm OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for job in quick edges raw chat directory edges-avx2 raw-avx2 chat-avx2
do
    flags=()
    if [[ "$job" == *-avx2 ]]; then flags=(--avx2); fi
    taskset -c 0,2,4 python3 -BuS "$d/collect.py" run --profile "${job%%-*}" "${flags[@]}" \
        --repo "$repo" --server "$server" --server-sha "$sha" --out "$work/$job.json"
    python3 -BS "$d/collect.py" check --profile "${job%%-*}" "${flags[@]}" \
        --server-sha "$sha" --out "$work/$job.json"
done
~~~

The optional `--model` argument on `run` accepts a local copy of the same GGUF. The collector requires fresh output paths. Its exit codes are 0 for matched results, 1 for a recorded parity rejection and 2 for invalid evidence.

## Additional score control and paired timing protocol

The [timing driver](timing.py) requires a passing score proof with at least one extended hit. Four independent pairs alternate which policy runs first in the order blocks, partial, partial, blocks. Both arms launch a fresh single-slot server per pair. Each launch uses the eight exact token arrays from its score proof. Full score hashing is disabled. The actual dispatch, prefix credit, ordered delivery, complete output IDs, response text and finish state must match that proof.

The sequence wall clock starts immediately before the first HTTP completion request and ends after all eight responses have been read. Cumulative arrival times refer to complete responses because the endpoint is nonstreaming. Server prompt and generation totals come from the response counters. The additional setup clock measures startup until the helper yields a ready client. Setup plus sequence excludes the intervening verification requests. All clocks omit model hashing, tokenization and server teardown. The bounded sample, repeated inputs across launches and potentially warm filesystem cache limit generalization to other machines or cold CLI startup.

In the same shell after rebuilding, use the following commands. Run timings only after the matching score check passes. If the fields questions earn no extra credit, that workload is ineligible for timing.

~~~bash
common=(--repo "$repo" --server "$server" --server-sha "$sha")
taskset -c 0,2,4 python3 -BuS "$d/fields.py" run "${common[@]}" --out "$work/fields.json"
python3 -BS "$d/fields.py" check --server-sha "$sha" --out "$work/fields.json"
taskset -c 0,2,4 python3 -BuS "$d/fields.py" run "${common[@]}" --avx2 --out "$work/fields-avx2.json"
for profile in raw chat fields
do
    taskset -c 0,2,4 python3 -BuS "$d/timing.py" run "${common[@]}" \
        --proof "$work/$profile.json" --out "$work/time-$profile.json"
    python3 -BS "$d/timing.py" check --server-sha "$sha" \
        --proof "$work/$profile.json" --out "$work/time-$profile.json"
done
~~~
