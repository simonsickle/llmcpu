# Reusing a document during JSON extraction on one CPU slot

On Qwen3 0.6B Q8_0, four questions about the same 12-row directory took a median **3.95 seconds with prefix reuse and 5.38 seconds with fresh prompt processing**. The median paired speedup was **1.388×**, with reuse faster in all four pairs. Both arms used the same verified proposals. This measures the added benefit of retaining part of the document in the running server.

The model returned the right values in order for Name, City and Desk. Team omitted Jade and Kite. **None of the four answers met the one-string-per-line instruction.** For the three arrays with correct values, the median paired speedup was 1.342×. Every configuration reproduced the same outputs, including those mistakes.

[All measurements and controls](summary.md) · [Capture ledger](captures.jsonl) · [Build fingerprints](build.json) · [Reproduce](REPLAY.md)

## Where the savings came from

The [input directory](driver/staff.csv) has four fields. Each request includes its own question and the same data, with no preceding answers. The first response fills the slot. Subsequent requests can reuse only prompt positions computed for the immediately preceding question. The sampler, grammar and guesses start over. No separate prefix preparation, disk checkpoint or draft model is involved.

| 12-row proof | Prompt IDs evaluated | Target calls | Discarded score rows |
|---|---:|---:|---:|
| Direct greedy, fresh | 972 | 225 | 0 |
| Direct greedy, partial reuse | 444 | 225 | 0 |
| Schema and column guesses, fresh | 972 | 55 | 33 |
| Same guesses, whole blocks | 972 | 55 | 33 |
| Same guesses, partial reuse | 444 | 55 | 33 |

The [score proof](raw/resident84-12-proof.json.gz) includes two fresh direct controls with 512- and 256-token microbatches. The other cases use 256. All six arms matched on **225 delivered IDs and 34,185,600 FP32 values per arm** across these four questions. The test hashes all 151,936 raw scores before sampling each token. The archive preserves those hashes, the complete decision traces and the input and output IDs. It retains rejected branches separately from the accepted history.

The [column probe](../columns/README.md) tries the next two values after the first string and separator identify a source column. The ordinary row learner takes over when the model confirms two complete transitions. The 55 calls include all prefill and generation batches that delivered at least one ID. A wider batch can score multiple guesses and discard some after the first mismatch. The proposal method reduced the number of target calls. Reusing the prefix reduced the prompt work inside those calls.

Each prompt contained 243 IDs. Neighboring questions shared 194. The existing [256-token rule](../../batching/prefix-blocks/README.md) could reuse none of them. The [guarded final-chunk rule](../../batching/prefix-blocks/partial/qwen/README.md) reused 176, leaving 67 to process on each subsequent request. The server still computes the last prompt position. It keeps the attention path on the same side of the 64-query threshold and removes only complete 16-position prompt tiles. These constraints were tested on this model and layout. Earlier [cut controls](../README.md#why-the-original-boundary-failed) show why reusing the longest possible prefix can change the answer.

## What was timed

[Timing JSON](raw/resident84-12-time-fresh.json.gz) · [Timing console](raw/resident84-12-time-fresh.log) · [Proof console](raw/resident84-12-proof.log)

Each arm used a fresh CPU server and one unrelated warm-up question. The timed interval sums four independent streamed HTTP requests, including the initial full prompt and all wrong answers. The first arm in successive pairs was fresh, partial, partial, fresh. The first real request in each arm received no prefix credit. Its time varied even without a cache hit. Server setup, warm-up, template inspection, the final plain reset and shutdown are outside the comparison.

The timing runs disabled full-score hashing. They retained delivery and batch traces and had to match the proof on every answer, including the EOS ID, visible text, finish reason and speculative decisions. The two timing arms used one mapped model on three Linux CPU workers, logical CPUs 0, 2 and 4 of an AMD EPYC 9V74 VM with AVX-512 VNNI. No GPU was measured.

## Scope and controls

The [native change](source/overlay.patch.gz) is an opt-in experiment against the combined [bundle83 source](../../batching/rebuild83/README.md). It restricts this path to the measured mapped Qwen3 model and layout, a 2,048-position context, one slot, actual partial rollback support and a single schema drafter. The target can verify up to 15 guesses per pass. The launcher checks the native capability before requesting reuse.

The [control sequence](raw/resident84-controls-proof.log) retained a 16-ID match when the first data row changed. Two neighboring 24-row requests shared 336 reusable IDs. The next schema request after an eight-token cap received zero credit, as did the request after a plain reset. The same responses were also checked without reuse. These are diagnostic conditions. They are excluded from the primary four-request clock.

The [inventory](driver/inventory.tsv) comes from the eleven single-file entries in the launcher's model registry. Each question requests an ordered array of strings, including repeated values. It permits inline formatting. The roster's stricter line-layout instruction is graded separately. Only completed runs enter the ledger.

## Check without a model

Use Python 3.11 or newer from this directory.

~~~sh
python3 -BS archive.py
python3 -BS test_archive.py
sha256sum -c SHA256SUMS
~~~

The [auditor](archive.py) replays the [frozen protocol](driver/protocol.py) on the recorded data. It checks the input fixture, rendered prompt IDs, independent cache calculation, full score and delivery traces, counts, paired timing order and each clock report's exact prerequisite proof. Every console line is regenerated, including the hash of its original compressed file. The [source checker](provenance.py) rebuilds the changed files from archived preimages. A new inference run is required to regenerate model scores.
