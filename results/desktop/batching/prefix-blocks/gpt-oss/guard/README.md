# GPT-OSS prefix rewind checks

The original 512-cell sliding-window ring kept the expected physical order through **85 synthetic requests** on the b13171 cache allocator. The guard observed 45 hits and 40 full resets, including a reset after an intentionally damaged cell order. It checked 86,636 writes and 415,991 visible column positions across 514 prompt and generation batches. The [original transcript](raw/run.txt) also records a deliberate stale-cursor counterexample outside the supported queue.

This study checks cache metadata and prompt accounting. It uses synthetic tokens and tensor descriptors, with no model file or tensor computation. The [ordinary ring study](../ring/README.md) covers real GPT-OSS scores. Timings and model quality cannot be inferred from the metadata checks.

## When a prefix can be kept

The server admits one plain text slot with a 2,048-cell base cache, a 512-cell sliding cache, a 128-token attention window and 256-token prompt microbatches. A usable prefix ends on a full block. It must leave the final token of both prompts outside the saved blocks. The actual number of generated tokens matters because the last sampled token has no KV entry.

For example, two consecutive prompts of length 510 can share the first 256 IDs. If the earlier request generated three tokens, its cache holds 512 positions. Dropping 256 positions leaves the correct ring cursor. If the earlier request generated four tokens, its cache holds 513 positions. Dropping 257 positions crosses physical cell zero. The guard declines and the server starts fresh.

| Boundary check | Observed result |
| --- | ---: |
| Seven cuts from 256 to 1,792 crossed with all 2,048 cache lengths | 14,336 combinations |
| Accepted end positions in the next block | 1,792 |
| Malformed cell layouts rejected | 13 |
| Partially occupied ring boundaries checked | 6 |
| Incompatible model and context controls rejected | 33 |
| Invalid previous prompt credits rejected | 18 |

The native test constructs each full history in order and examines both stores. It also swaps physical positions while retaining the used count and both position extrema, removes cells, changes sequence membership, duplicates a position and tests sparse histories after earlier rewinds. The [Python tests](queue_check.py) additionally enumerate 197,632 combinations of cut, end and oldest retained position allowed by the guard. That count describes a conservative envelope. Some combinations are unreachable by a particular queue.

## Why the cursor matters

In [b13171](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/llama-kv-cache.cpp), the allocator's search cursor is private. The last write sets it one past the last physical index. After `total` consecutive positions the cursor is `(total-1)%capacity+1`. In particular a completed ring has cursor 512 before the next search wraps to zero.

1. A cache miss clears both metadata stores and starts the next prefill at physical cell zero. The server disables shifting, checkpoints, external restoration and other slots for this route.
2. The [candidate](../integrated/build-inputs/release.patch.gz) checks both physical layouts before awarding credit. For a cut on a 256-token boundary, removing one to 256 positions cannot cross the end of the ring. [Sequence removal](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/llama-kv-cells.h#L313-L330) returns the smallest physical index freed. The allocator lowers its cursor to that index if the old cursor is larger. On these histories it lands at `cut%512`.
3. At least 256 previous positions survive. The cursor is 0 or 256, so the allocator's restart condition `head > used + 2*batch_length` stays false, even on a one-token suffix. The [server's reuse check](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/tools/server/server-slot-sched.cpp#L13-L47) also has more than the 127 prior positions needed by the first query.
4. A new batch writes at most 256 positions. Any old ring entry it can overwrite is at least 257 positions behind the first new query. The test checks the new physical indices, token IDs, both padded attention dimensions and the visible cell list in physical order. Older masked cells can differ between a fresh run and a rewound run.

**The guard cannot certify an arbitrary external cursor.** The negative control retains the valid cell layout after 769 writes but manually changes the ring cursor from 257 to 0. The cells alone still pass. Removing the suffix at cut 768 leaves cursor 0, so the next allocation chooses cell 0 instead of 256. No supported queue operation creates that state in this test. Even the public `find_slot` probe before removal cannot generally recover the cursor. With 512 positions and cut 256, cursors 512 and 0 both predict cell 0 before removal but lead to different placements afterward. Restoring external cache state or changing the allocator would require reviewing this assumption.

An ordinary long suffix causes a clean zero-credit request. If the server unexpectedly rejects a logically eligible hit because physical storage is inconsistent, the native path recomputes from zero. The Python client then raises on the unexpected cache count. The synthetic corruption test exercises the server-side recovery separately. The [client checks](queue_check.py) exercise both normal outcomes and the mismatch error.

## What ran

[extract.py](extract.py) assembles 17 fragments from the original [candidate source](../integrated/build-inputs/release.patch.gz), the [base revision](https://github.com/simonsickle/llmcpu/commit/522acd69fb19095d27988436a9ba377ac66cd4097f841fdd26bf48eebe56a384) and [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/tree/88405c1afe4557e6e90e078650d94d61a3a568aa). The [source receipt](raw/source.json) records each input, fragment and generated translation unit by SHA-256. Regenerate the translation unit locally from those trees. This directory contains the original [fixture](state.cpp.in) and [test cases](exercise.inc).

The native test uses the candidate's full model predicate and rewind function, the prompt-block helper and the injected admission, credit, cleanup and retry decisions. From b13171 it uses cell bookkeeping, single-cache and paired-cache removal, masking, speculative allocation and rollback in `prepare`, actual placement, padded dimensions and the server's live reuse decision. The fixture supplies plain text microbatches, one sequence, mock model descriptors, a simple token-prefix comparison and no checkpoints. It omits HTTP, actual model loading, graph execution and sampling. The [compiler log](raw/build.txt) records one unused debug variable because the fixture suppresses upstream debug logging.

## Validate and regenerate

From the repository root, Python 3.11 or later can validate the [manifest](manifest.json), staged diff, [console receipt](raw/metadata.txt), raw captures and expected work totals. The mutation tests reject damaged totals, missing controls and changed inputs.

~~~bash
d=results/desktop/batching/prefix-blocks/gpt-oss/guard
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/verify.py"
python3 -BS "$d/test_verify.py"
~~~

For source regeneration, use the exact upstream checkout in `.deps/llama.cpp` from the [Linux desktop setup](../../../../../../DESKTOP.md#linux-x86-64), or point `upstream` at the same commit elsewhere. The guard needs no GGML libraries. The original Linux x86-64 run used GNU C++ 14.2, C++17, assertions enabled and affinity to CPU 1. The generated source and output are checked byte for byte. Toolchain changes may alter the executable hash.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/prefix-blocks/gpt-oss/guard"
upstream="$PWD/.deps/llama.cpp"
base=522acd69fb19095d27988436a9ba377ac66cd4097f841fdd26bf48eebe56a384
work=$(mktemp -d)
src="$work/src"
g="$work/guard"
mkdir "$src"
git archive "$base" src/desktop scripts tests | tar -x -C "$src"
(cd "$src" && gunzip -c "$d/../integrated/build-inputs/release.patch.gz" | git apply -)
python3 -BS "$d/verify.py" --source "$src"
python3 -BS "$d/queue_check.py" --candidate "$src"
python3 -BS "$d/extract.py" --candidate "$src" --upstream "$upstream" \
    --reference "$d/raw/source.json" --out "$g"
g++ -std=c++17 -O1 -Wall -Wextra "$g/state.cpp" -o "$g/state" > "$g/build.log" 2>&1
env -i PATH="$PATH" LLMCPU_PREFIX_OSS=gpt-oss-20b LLMCPU_INDEPENDENT=kv \
    "$g/state" > "$g/run.log" 2>&1
python3 -BS "$d/verify.py" --source "$src" --fresh "$g"
~~~

The client test extracts four plain queue helpers from the original Python source and supplies synthetic tokenization and completion responses. It checks 57 requests each for reuse and recomputation, common-prefix boundaries, generated-token credit, early EOS and malformed counters.
