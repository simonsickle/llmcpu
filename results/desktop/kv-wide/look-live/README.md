# AVX-512 key packing and prefetch in Qwen3 0.6B

[Results](summary.md) · [Record digests and ratios](manifest.json) · [Isolated attention experiment](../look/README.md)

This Linux CPU replay measures how much of an attention speedup survives the rest of the Qwen3 0.6B Q8_0 decode graph. One mapped model and a single context serve all four settings. The same two-head grouped loop calls each setting through the same function table.

| Arm | Score reduction | Software prefetch |
| --- | --- | --- |
| A · Original | Released AVX-512 helper | Off |
| B · Packed | Two keys at a time | Off |
| C · Packed with hints | Two keys at a time | Keys and values |
| D · Hints | Released reduction | Keys and values |

The [native source](../look/native/look.inc) combines two adjacent keys during score reduction. Each key retains its original FP32 accumulation and horizontal addition order. A lone key at the end uses the original helper. Hints request the four 64-byte offsets within a 256-byte head slice eight positions ahead. The code forms each request only within the current visible run. The value step, softmax, worker boundaries and b13171 partial reduction remain common to all arms.

## Graph and score checks

The [generator](generate.py) starts from the digest-pinned [traversal replay](../traversal/generate.py), uses the original grouped helper and the [four-arm transformations](../look/native/prepare.py), and checks the generated kernel files against their synthetic build hashes. The [adapter](bridge.cpp) delegates prefill to the ordinary operator. It requires the released AVX-512 gate, three workers, 16 query heads, eight KV heads, 128 coordinates, FP16 key and value strides of 2,048 bytes and a visible key beyond the first 2,048 positions. Each declined call invalidates the replay. The F16C grouped selector stays unset.

At each prefix of 2,048 and 3,584 tokens, each arm follows 16 greedy steps from the same prompt. The driver rolls back the continuation after each trial. It checks the complete finite vocabulary rows by byte comparison and verifies the selected tokens. [The controller](measure.py) also checks prompt IDs, all 34 FP32 row digests, mapped Q8_0 activation, model bytes, worker placement and the build seal. The [primary check](../raw/kvbench65-check-qwen3-0.6b.json.gz) supplies an independent b13171 replay of the 32 continuation rows. The other two rows are the last prompt score at each prefix.

Each counted step requires 84 successful layer-worker chunks, 224 head-pair visits per visible position and 174,720 partial floats. The latter two counts are inferred from the validated mask and returned chunks. The assembly checks look for vector FP16 conversion, FMA, prefetch and both packed score instantiations. A scalar oracle checks 23,520 scores and 122,880 value coordinates per arm. Synthetic split tests compare 99,840 FP32 partials per arm, exercise 24 declines and rerun disabled-selector controls.

### Guard correction before graph measurement

The first synthetic test inserted a NaN in the last head pair and expected every output to remain untouched. The original helper had already written the first 14 heads when it declined, so the guard failed. The [corrected fixture](../look/native/guard.inc) requires exactly those earlier writes and untouched last-pair outputs, padding and peer slots. It also injects a NaN in the first pair and requires zero writes there. The arithmetic kernels stayed unchanged. This replay uses the corrected fixture.

## Timing protocol

Timing requires the exact score report from the same linked build. For each length the replay first runs counted A, B, C and D continuations, then 24 timed rotations, then counted D, C, B and A continuations. The [fixed schedule](../look/native/report.py) contains each permutation once. Every arm occupies each position six times and each pair runs in both relative orders twelve times. All 3,072 timed steps compare full FP32 logits after synchronization and outside the clocks.

The elapsed and process CPU clocks cover execution and synchronization of each single-token graph. Tracing and coverage counters are off in those intervals. Startup, prompt processing, logits checks, greedy choice, rollback and serving overhead are excluded. The 24 rotations reuse a single history per length. The comparison describes this mapped model, layout and CPU placement.

## Offline verification

Run from this directory with Python 3.11 or newer. These checks read the published inputs and captures without loading model weights.

~~~bash
sha256sum -c SHA256SUMS
python3 -BS test_measure.py
python3 -BS archive.py
~~~

Use `archive.py --complete` to require both the score and timing records. The archive checker verifies the raw transcripts, driver digests, build seal, score histories, order, counted coverage, clocks and summary. It recomputes all six pairwise comparisons with the isolated attention parser as an independent check. Supplying the original `--work` also checks the linked files against the captured build.

## Fresh replay

Run at the repository root. The [inputs](inputs.sha256) and [kernel sources](native.sha256) pin the original build. The experiment uses Linux x86-64, AVX-512 VNNI, GCC, GNU binutils, OpenSSL development headers, the [b13171 static archives](../probe/static.sha256), the pinned Qwen3 weights and CPUs 0, 2 and 4. Use a fresh executable scratch directory. Keep capture logs separate from the archive. The controller requires exclusive access to the model file.

~~~bash
set -euo pipefail
d=results/desktop/kv-wide/look-live
out=$(mktemp -d /dev/shm/kv-look.XXXXXXXX)
work="$out/build"
taskset -c 1 bash "$d/build.sh" "$work"
seal=$(sha256sum "$work/seal.sha256" | cut -d' ' -f1)
runner=(taskset -c 0,2,4 python3 -BuS "$d/measure.py")
flags=(--work "$work" --seal "$seal")
proof="$out/kvlook86-live-check"
clock="$out/kvlook86-live-time"
"${runner[@]}" check "${flags[@]}" --out "$proof.json" >"$proof.log" 2>&1
"${runner[@]}" time "${flags[@]}" --proof "$proof.json" --out "$clock.json" >"$clock.log" 2>&1
python3 -BS "$d/measure.py" audit --seal "$seal" --out "$proof.json" | cmp - "$proof.log"
python3 -BS "$d/measure.py" audit --seal "$seal" --proof "$proof.json" --out "$clock.json" | cmp - "$clock.log"
~~~

To create a new archive, copy only the driver, tests, receipts and this README into a clean sibling directory. Use its `archive.py --work DIR --seal HASH --add PATH` with the original JSON and same-stem log. Supply the check first or both JSON paths together. The collector refuses duplicate captures.
