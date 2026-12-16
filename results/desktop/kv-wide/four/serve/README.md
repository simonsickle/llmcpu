# Qwen3 4B with two query heads per kernel call

[Results](summary.md) · [Capture identities](captures.json) · [Native build](../build.json) · [Original 4B comparison](../../README.md)

The 4B model has 32 query heads and eight key/value heads. Each group of four queries reads a shared key and value history. This test runs two consecutive pairs through the same two-head kernel and checks the dedicated four-query dispatch marker. The [separate four-head experiment](../../quad/README.md) used a different kernel.

## Test design

Three Linux servers map the same Qwen3 4B Instruct 2507 Q4_K_M file. Each runs on CPUs 0, 2 and 4 with three workers, CPU-only inference, a 4,096-token context, FP16 keys and values, and one slot. The test observes the bundled launcher’s flags and environment, worker masks, process status, memory usage and request totals. Only one HTTP request is active at any time. On timed requests the other two processes together may advance by at most one CPU accounting tick. Linux can share mapped weight pages, so adding the three reported resident sizes would double-count memory.

| Path | Switches |
| --- | --- |
| Control | Ordinary attention |
| Pair | `LLMCPU_KV512=1` |
| Hint | `LLMCPU_KV512=1 LLMCPU_KV512_PREFETCH=1` |

Each request generates 17 greedy tokens, so there are 16 singleton decode steps after the first prediction. The first request ends its prompt at exactly 2,048 keys. The next graph sees the 2,049th key and must emit the paired and four-query markers in Pair and Hint. Only Hint must emit the prefetch marker. An optional AVX2-only score control sets `LLMCPU_VNNI=0` and `LLMCPU_AVX512=0` on all three paths and requires no wide markers.

| Request per path | Prompt IDs | Cached IDs | Newly processed IDs |
| --- | ---: | ---: | ---: |
| First directory prefix | 2,048 | 0 | 2,048 |
| One-token branch | 2,049 | 2,048 | 1 |
| Longer directory prefix | 3,584 | 2,048 | 1,536 |
| One-token branch | 3,585 | 3,584 | 1 |

The directory comes from [the synthetic staff list](../../../document-alignment/staff.csv). Every server must tokenize the first 3,584 IDs exactly as in the [published plain 4B run](../../raw/kvbench65-check-qwen3-4b.json.gz). The controller extends each aligned prompt with an existing directory token that differs from both its generated continuation and the next directory ID when present. This ensures an unambiguous cache rewind.

The score pass enables `LLMCPU_TEST_SLOT_LOGITS=1`. It compares SHA-256 digests of every pre-sampling FP32 vocabulary row, all delivered IDs, text and cache counts across the three paths. Each path covers 68 vectors of 151,936 scores. The automatic run must also reproduce both aligned 17-vector trajectories and winning IDs in the earlier 4B comparison. That experiment independently checked 16 continuation vectors at each length against b13171. The AVX2 control compares its paths to one another at fixed dispatch.

Timing requires the exact automatic score report. It reuses the same GGUF, binary, native source pins, launcher and prompt IDs with score logging disabled. Each warm one-token branch is repeated six times per path. All six launch orders occur once at each length. The servers stay resident. Every timed answer must match its score proof. The primary interval starts with the first delivered token and ends with the seventeenth. The report also includes server-reported generation, prompt, first-token and whole-request times. These warm decode intervals exclude model loading and initial directory processing.

## Verify offline

From the repository root with Python 3.11 or newer, run the checks below. These commands require no model or executable. The fixture tests use synthetic streams and a mocked launcher. The collector checks the actual archived reports, original console transcripts and native identities, then regenerates the table in memory.

~~~bash
set -euo pipefail
d=results/desktop/kv-wide/four/serve
python3 -BS "$d/test_four.py" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

Use `--complete` on the collector to require both the automatic check and timing. Add `--require avx2` to require the fallback check as well.

## Repeat on Linux

Use the [native source and build](../README.md) on an AVX-512 VNNI CPU with CPUs 0, 2 and 4 available. Put the mapped file in `models/qwen3-4b/Qwen3-4B-Instruct-2507-Q4_K_M.gguf` inside the export and the executable at `build/linux/bin/llama-server`. Make sure each of the three server processes can allocate its own cache and work buffers. Start from the repository root, set `repo` to the absolute path of the export, and use a fresh directory for each set of results.

~~~bash
set -euo pipefail
d=results/desktop/kv-wide/four/serve
sha=$(sha256sum "$repo/build/linux/bin/llama-server" | cut -d' ' -f1)
export TMPDIR=${TMPDIR:-/tmp}
out=$(mktemp -d)
check=$out/four95-mapped-check
fallback=$out/four95-mapped-avx2-check
timing=$out/four95-mapped-time
args=(--repo "$repo" --server-sha "$sha" --pins "$d/after.sha256")
run=(taskset -c 0,2,4 python3 -BuS "$d/four.py")
python3 -BS "$d/test_four.py" --source "$repo" -v
"${run[@]}" check "${args[@]}" --out "$check.json" >"$check.log" 2>&1
"${run[@]}" check "${args[@]}" --avx2 --out "$fallback.json" >"$fallback.log" 2>&1
"${run[@]}" time "${args[@]}" --proof "$check.json" --out "$timing.json" >"$timing.log" 2>&1
~~~

Recheck the fresh reports offline with the same arguments. Changing the score proof or any recorded ID, work count, marker or score digest invalidates the dependent report.

~~~bash
audit=(python3 -BS "$d/four.py" audit "${args[@]}")
"${audit[@]}" --out "$check.json" | cmp - "$check.log"
"${audit[@]}" --avx2 --out "$fallback.json" | cmp - "$fallback.log"
"${audit[@]}" --proof "$check.json" --out "$timing.json" | cmp - "$timing.log"
~~~

## Archive original runs

For the first capture in a new archive, place the two drivers, two tests and this README in an empty `serve` directory beside the parent build record. The collector requires the original server digest in `../build.json` and copies `../after.sha256` on initialization. Keep the three original JSON filenames above and their console logs together. Existing records are immutable. The optional `--compare` checks the exact bytes in that original directory, including its clocks.

~~~bash
python3 -BS "$d/collect.py" --initialize --add "$check.json"
python3 -BS "$d/collect.py" --add "$fallback.json" "$timing.json" --complete --require avx2
python3 -BS "$d/collect.py" --complete --require avx2 --compare "$out"
~~~
