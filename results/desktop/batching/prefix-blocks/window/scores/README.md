# Full-score checks for an eight-request prefix window

[Results](summary.md) · [Prefix counts](summary.json) · [Report hashes](manifest.json) · [Build and fixture inputs](sources.json)

This comparison tests whether reordering eight independent requests can increase reuse of complete prompt blocks while preserving every generated score row. It covers one mapped, CPU-only server at a time. The result concerns cached prompt tokens. It does not measure elapsed time.

## Workload

[questions.py](questions.py) generates three editions of a fictional staff directory. The first two share an initial section. Questions about the three editions are interleaved. The client receives raw text, tokenizes each prompt with special tokens enabled and uses the same eight requests for all policies.

| Policy | Execution order | Prompt cache |
|---|---|---|
| fresh | Input order | Disabled |
| blocks | Input order | Reuse complete blocks from the previous prompt |
| window | The client's actual `prefix_order` function | Same complete-block policy |

Each launch starts with an empty slot. Each request asks for eight greedy tokens with seed 1, temperature zero and EOS ignored. This fixed budget lets the checker compare exactly 64 output steps per policy. A separate command-line benchmark can exercise natural stopping and process startup. The full-score launcher calls the client tokenizer and planner directly and streams requests through the shared prefix study's `request` and `check_trace` routines.

All three policies use the same GGUF and executable within a model. Runs use three CPU workers on Linux guest CPUs 0, 2 and 4 with mask `0x15`, a single 2,048-token context, 256-token microbatches, mapped weights, no repacking, no draft model and zero GPU layers. The client checks slot admission and requires the mapped CPU product markers, including AVX-512 VNNI. The score probe hashes the full FP32 vocabulary vector before each sampled ID. Each compressed JSON retains the prompt IDs, response text, generated IDs, score digests, execution order, cache decisions, slot-view trace, server delivery trace and CPU markers.

The independent [validator](proof.py) restores ownership by original row index. It checks the complete token and text sequences, prompt IDs and all score hashes against fresh prefill. It also reconstructs every slot position, delivered ID and 256-token cache decision. The server's common-prefix counter can include tokens generated for the prior answer. The cache credit is stricter. It stops before the last token of each prompt and excludes generated answer tokens. The audit compares score digests and cannot recover the floating-point arrays or grade the answers.

## Independent optimality check

Each complete prompt block earns 256 tokens of credit if two consecutive requests share the prefix ending at that block. For every nonempty block prefix P, let C be the set of input rows with that prefix and at least one token beyond it. If the rows in C occupy r contiguous runs in the chosen order, they contribute exactly |C| − r adjacent hits for P.

At least one run is necessary. When both fixed endpoints belong to C and any row lies outside C, at least two runs are necessary. The resulting upper bound for each prefix is

~~~text
|C| − 1 − indicator(both endpoints belong to C and C excludes at least one row)
~~~

The verifier enumerates these prefixes from the measured token IDs. Singleton groups contribute zero. It sums the per-prefix bounds, multiplies by 256 and requires the observed cache total to equal that bound. Equality certifies optimality on these requests among all permutations preserving the first and last rows. The calculation uses no tie-breaking rule or planning heuristic. The validator also rejects unnecessary reordering when input order already reaches the bound.

## Verify without a model

Run from this directory with Python 3.11 or later in the repository containing the shared prefix study. `--complete` requires records for both models. Omit it when verifying an incrementally published subset. The optional client check repeats the actual planner on the archived token IDs. Use the [measured client export](../README.md#rebuild-the-measured-client) for the optional planner and mock checks. The first command uses only the archived results.

~~~bash
scores="$PWD"
# Use the patched export from the parent study.
source="$work/source"
python3 -BS "$scores/archive.py" --complete
python3 -BS "$scores/archive.py" --repo "$source" --complete
WINDOW_TEST_REPO="$source" python3 -BS "$scores/test_scores.py"
~~~

The tests exhaustively enumerate small fixed-endpoint permutations, exercise terminal block boundaries and forced splits, and reject altered IDs, text, hashes, CPU markers and traces. Setting `WINDOW_TEST_REPO` also exercises the measured client with synthetic streams and no HTTP calls. Use `archive.py --extract` followed by a new directory name to recover the original report bytes and any retained console output.

## Fresh replay

Use the same Linux CPU mask and the release server built with llama.cpp b13171. The [input pins](sources.json) identify the expected helper files, client, server, model revisions and raw question fixture. Place the original GGUFs in the source checkout's model directory. The default launcher checks the measured executable digest. For a separately rebuilt server, supply that binary's digest consistently to the launcher and auditor. Run the commands below after setting `source` and `scores` as above.

~~~bash
set -euo pipefail
binary="$source/build/linux/bin/llama-server"
server_sha=$(sha256sum "$binary" | cut -d' ' -f1)
work=$(mktemp -d)
out="$work/output"
mkdir "$out"
export OPENBLAS_NUM_THREADS=1
python3 -BS "$scores/archive.py" --commands > "$work/commands.sh"
source "$work/commands.sh"
python3 -BS "$scores/archive.py" --repo "$source" --fresh "$out"/*.json --binary-sha "$server_sha" --complete
~~~

The fresh check leaves the published records unchanged. To append original-server captures, use `archive.py --add` followed by one or more named JSON files. An adjacent same-stem console log is checked when present. The importer preserves the original JSON bytes under lossless gzip compression, verifies previous records first and refuses changed replacements.
