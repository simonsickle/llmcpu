# One-slot CPU prefix reuse at 4,096 and 8,192 tokens

[Verified comparisons](summary.md) · [All measurements](summary.json) · [Report hashes and replay commands](manifest.json) · [Source identities](sources.json)

This study tests whether long shared documents can reuse complete 256-token prompt blocks while preserving the full sequence of pre-sampling score rows. The candidate accepts 4,096-token contexts for Granite 3.0 1B A400M Q4_K_M and Qwen3 0.6B Q8_0, and 8,192 tokens for Qwen3 only. The [summary](summary.md) lists the combinations with recorded evidence.

## Three questions and six controls

The [fixture](protocol.py) expands a [public fictional staff directory](../../../../document-alignment/staff.csv) to 192 rows in eight branches at 4K and 336 rows in fourteen branches at 8K. Each branch rotates the city, team and desk assignments separately. Three questions ask about Amina's city in East, Willem's desk in the last branch and Clara's team in Lake. These checks compare computation and output identity. They do not grade factual accuracy.

Each policy starts a separate mapped CPU server with one slot. The context and logical batch both equal the requested length. Microbatches contain up to 256 tokens. Prompt processing and token generation both use three workers on Linux CPU IDs 0, 2 and 4. GPU layers, context shifting, speculative decoding, shared KV storage, automatic prompt caching, checkpoints and RAM cache are disabled.

| Policy | Server | Request |
| --- | --- | --- |
| Fresh | Block policy disabled | Recompute all input tokens |
| Recompute | Block policy active | Use the candidate's `--recompute-prefix` |
| Reuse | Block policy active | Use `--reuse-prefix` and the previous prompt only |

For the two block-enabled arms, the [launcher](run.py) calls the candidate's argument parser and mapped one-slot queue with `--raw`, `--ctx` and the selected policy. The fresh control calls the same queue directly and removes the policy flag before server startup. The harness substitutes a fixed-budget [streaming request](../../run.py) for the usual completion transport. Greedy sampling uses seed 1 and ignores EOS for exactly eight generated IDs per request. This lets the comparison cover the same steps on all arms. Each proof captures one SHA-256 digest over the entire FP32 vocabulary vector at every generated position. The archive preserves hashes, token IDs and text. It does not store the floating-point arrays.

After the directory questions, the proof adds six requests on the same server. Let N be 2,048 at 4K or 4,096 at 8K.

| Request | Prompt | Expected credit in reuse mode |
| --- | --- | ---: |
| Short | An unrelated instruction shorter than one block | 0 |
| Below | First N − 1 directory IDs | 0 |
| Boundary | First N directory IDs | N − 256 |
| Continuation | The boundary prompt plus its actual first generated ID | N − 256 |
| Repeat | Identical continuation | N |
| Limit | A directory excerpt filling the context except eight answer tokens and two spare positions | N |

A hit must be a complete block below the last token of both prompts. Even if the previous prompt and the first answer ID both match stored KV, that answer cannot extend credit. The [checker](protocol.py) independently enumerates complete prompt blocks with the shared [audit routines](../../audit.py). It reconstructs the full common-prefix count from the previous prompt and all but the last delivered answer token. It also checks server slot views, absolute positions, cache counts, pre-sampling score hashes, streamed IDs, output text, CPU controls, ISA markers and the complete launch command after removing the variable port.

The optional AVX2 proof uses the same executable with AVX-512 and VNNI disabled. The checker requires the expected AVX2 products and rejects wider markers. It compares every row with the normal build's fresh reference for that context. The comparison uses a single tested host and executable.

## Timing protocol

Timing requires the exact bytes of the corresponding successful normal score proof. Each timed launch repeats only the first three questions, with the same input IDs, responses, generated IDs, placement, batch and cache counts. Token delivery tracing stays enabled. Score hashing is disabled. A pair compares recomputation (A) and reuse (B), in launch order AB, BA, BA, AB. A faster B earns one win. Paired ratios divide A by B within each pair. The report shows separate medians for each mode, the ratios and each launch order.

The queue clock starts after the server is ready and the harness has checked its slot. It includes the client's queue processing, tokenization, initial fill, follow-up requests, streaming and output handling in memory. The first input row has already been parsed. Setup, executable and model checks, process exit and the six extra correctness requests are outside this clock. File checks can warm the OS page cache. Each request's first-token clock runs from sending its token IDs to the first streamed event carrying an ID. This differs from whole-command latency.

## Check offline

From this directory inside the repository, use Python 3.11 or newer. No weights or native executable are needed.

~~~bash
python3 -BS archive.py
python3 -BS test_records.py
python3 -BS test_archive.py
sha256sum -c SHA256SUMS
~~~

`archive.py` validates each stored record, its exact console transcript, the proof dependency for timed runs and all generated summaries. Add `--complete` to require the normal proofs for all three supported settings. Add `--require avx2` or `--require time` to require that phase for all three. Use `--extract` with a new directory path to restore the original uncompressed report bytes and logs.

To append original-server captures, use `python3 -BS archive.py --add` followed by the named JSON paths. The importer also requires same-stem console logs. It verifies the existing archive and the complete merged set before writing new records and refreshing summaries and checksums. Repeating an identical import is safe. A changed replacement is rejected.

## Replay

Use the [source build](../README.md) and the pinned GGUF files. Set `source` to that patched checkout and `binary` to its Linux server. Begin in this report directory. The simulated CLI test checks the actual operator scripts with fake token streams, sockets and subprocesses. The subsequent replay runs the models on Linux with AVX-512 VNNI.

~~~bash
set -euo pipefail
study=$PWD
python3 -BS archive.py --repo "$source"
python3 -BS test_cli.py "$source"
server_sha=$(sha256sum "$binary" | cut -d' ' -f1)
work=$(mktemp -d)
out=$work/output
mkdir "$out"
export OPENBLAS_NUM_THREADS=1
python3 -BS archive.py --commands > "$work/replay.sh"
source "$work/replay.sh"
python3 -BS archive.py --repo "$source" --binary-sha "$server_sha" --fresh "$out"/*.json
~~~

Every command writes a new report and same-stem log. The replay gate checks all three policies against the archived fresh reference before accepting new timing values. A separately built executable may have a different digest. Keep its identity fixed across all captures.
