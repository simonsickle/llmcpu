# Returning the final GPT-OSS answer in a JSON Lines queue

[Verified records](summary.md) · [Hashes](manifest.json) · [Score checker](scores.py) · [Source changes](release.patch.gz)

The ordinary GPT-OSS chat template can produce more than one Harmony channel. Copying the entire completion into a JSON response can expose an intermediate message or an unfinished answer. The experimental client asks the bundled server for the sampled IDs and decodes only the validated final body. It accepts a direct final message or one analysis message followed by the new assistant role and a final message. Other channels, malformed transitions, unexpected stops and a token limit yield no answer. Inconsistent tokenizer or server metadata stops the command.

The explicit --answer-only option changes the prompt to continue a final message. This may affect answer quality and changes the generated history. Ordinary chat keeps the original input. Both return a response string with answer_status equal to complete for a valid answer, or JSON null and another status when there is no complete answer. The raw mode remains a plain text completion. It bypasses this parser.

## Method

Each [fixture](../integrated/cases.py) asks three simple arithmetic questions after a fictional shared directory. The checks use the same mapped GPT-OSS 20B MXFP4 model and Linux CPU masks 0, 2 and 4 on an AMD EPYC 9V74 guest. Each launch uses one 2,048-token slot, 256-token microbatches, the ordinary 512-position sliding cache, no GPU layers and host greedy sampling. The test requires AVX-512 VNNI matrix operations.

| Profile | Prompt IDs per question | Output budget | Comparison |
| --- | ---: | ---: | --- |
| chat | 339 | 96 | [Original ordinary chat](../integrated/raw/ossblocks58-chat.json) through the natural stop |
| short | 339 | 4 | First four decisions of that same chat reference, with null output required |
| final | 349 | 96 | [Original final continuation](../integrated/raw/ossblocks58-final.json) through the natural stop |

For each profile the [observer](scores.py) runs the actual CLI entry point twice with fresh servers. The first recomputes every prompt. The second allows block reuse on later questions, preserving the count of all generated IDs in the rewind calculation. The probe requires the original inputs, allocated caches, CPU placement, kernel evidence, decoded positions, score-vector hashes, generated IDs, prefix credit and exact serialized JSON Lines. Only a final answer ID may reach the detokenizer. The shorter control cannot call it at all. The observer adds diagnostics to the server launch, stores temporary native logs in memory and compares raw data before writing any record.

The archive stores per-position SHA-256 digests for all 201,088 FP32 scores, one digest per complete sampled sequence, launch parameters, output counts and console receipts. It omits the floats, generated text, sampled IDs and native logs from new captures. The offline checker recalculates every expected observation from the pinned reference, including the number and position of prompt and generation outputs. New inference is required to independently regenerate the floats. These are correctness checks on three prompts. They do not measure latency, general question-answering quality or GPU performance.

## Offline verification

From this directory in a checkout with the parent studies, use Python 3.11 or newer.

~~~bash
sha256sum -c SHA256SUMS
python3 -BS test_scores.py
python3 -BS archive.py
~~~

Add --complete to require all three profiles. The collector accepts new original JSON captures with --add, matching console logs of the same name with the .log extension and an explicit --server-sha for the first capture. It rejects replacement observations or a change in server identity.

## Live replay

Use a Linux host with AVX-512 VNNI, CPUs 0, 2 and 4 available and enough RAM for the 11.28 GiB GGUF. Start in the repository root. The commands prepare an isolated copy of the tested launcher and native code, download the model there and write new captures outside this archive. Keep the historical checkout containing the reference records available.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/prefix-blocks/gpt-oss/answers"
base=7e42badc378ba05b8f6945462c9076e14f4addf551d8827c96bdf1873d0e98cd
work=$(mktemp -d)
git archive "$base" scripts src tests | tar -x -C "$work"
gzip -dc "$d/release.patch.gz" | (cd "$work" && git apply -)
cd "$work"
bash scripts/build_desktop.sh
python3 scripts/fetch_desktop.py gpt-oss-20b
server="$work/build/linux/bin/llama-server"
pin=$(sha256sum "$server" | cut -d' ' -f1)
model="$work/models/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf"
for kind in chat short final
do
    out="$work/$kind.json"
    flags=(--profile "$kind" --server-sha "$pin" --out "$out")
    taskset -c 0,2,4 python3 -BuS "$d/scores.py" run "${flags[@]}" \
        --repo "$work" --model "$model" --server "$server" > "$work/$kind.log"
    python3 -BS "$d/scores.py" audit "${flags[@]}" | cmp - "$work/$kind.log"
done
~~~

A rebuilt executable can have a different SHA-256. Use the digest of the executable being tested. The checker still requires the pinned source files, model and historical score references.
