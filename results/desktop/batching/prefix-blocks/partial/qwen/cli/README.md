# Testing Qwen3 partial-prefix reuse through the JSONL launcher

The [Python client patch](candidate.patch.gz) adds an experimental `--partial-prefix` selector to the [tested native extension](../README.md). It requires `qwen3-0.6b --reuse-prefix`, one 2,048-position slot, mapped weights and three CPU workers. Selecting this option defaults the worker count to three. The queue accepts raw prompts or the model's nonreasoning chat template. It checks the GGUF name and size and both native slot markers at startup. The study hashes the complete GGUF before and after the launches. The user command relies on the verified download, without scanning the file again.

The CLI rejects an empty queue in this mode, zero-token inputs, impossible prompt counts, missing capability markers and cache credits that differ from the expected amount. The tested environments use default dispatch or, for the AVX2 control, both `LLMCPU_AVX512=0` and `LLMCPU_VNNI=0`. Independent launches remove inherited prefix selectors.

The [first patch](receipts/first.patch.gz) failed [two existing checks](receipts/first-python.log). An optional attribute lookup on a mock argument object created a value that the strict boolean check rejected. Reading the explicit argument dictionary preserves the default for callers that omit the option. The [revised export](receipts/release.patch.gz) passed the [359-test suite](receipts/python.log) with four skips. Only the revised launcher is considered for model results.

## Try the eight-question example

Use this after preparing the patched client below. The [fixture tool](example.py) writes the exact public prompts. It can also compare each reply with the requested staff-directory field. Eight complete answers can still include factual or formatting errors. The command checks only the local file you name.

~~~bash
python3 -BS "$d/example.py" fields --window > "$work/questions.jsonl"
python3 -BS "$client/scripts/batch_prompts.py" qwen3-0.6b "$work/questions.jsonl" \
    --reuse-prefix --partial-prefix --prefix-window 8 --steps 12 > "$work/answers.jsonl"
python3 -BS "$d/example.py" fields --window --grade "$work/answers.jsonl"
~~~

For the original chat prompts use `chat` and `--steps 8`. For raw completion use `raw`, `--steps 8` and add `--raw` to the command. Omit both `--window` and `--prefix-window 8` to keep the two directories grouped at input.

## Why the window planner still works

Each prompt contributes a path through its complete 256-ID blocks, excluding the final prompt token. The last chunk then has a separate terminal branch. Its tag records which side of the 64-query threshold it belongs to. The branch contains all eligible 16-ID tiles while reserving 16 or 64 IDs at the end. Each complete edge is worth 256, each terminal edge 16.

The common path between two inputs now has exactly the value of the [partial reuse rule](../README.md#eligibility). A terminal tile cannot match a longer prompt's full block or a tile from the other attention regime. Groups still nest, so the [fixed-endpoint scheduler](../../../window/scores/README.md#independent-optimality-check) can use the same selection rule with the new credit function. The client sends the first request immediately and keeps the last row fixed. Input-order delivery can delay early answers when a window reorders the work.

The [offline verifier](evidence.py) separately enumerates every allowed cut and checks all 720 permutations of six middle requests for the eight-row cases. A [dry run](test_driver.py) feeds all three prior controls through the exact patched parser with a mock server. Tests in the patch also cover repeated prompts, switching across 64 queries, multiple windows, empty tokens, incompatible settings, slot markers, stale credit and worker isolation.

## Command evidence

The [command results](summary.md) compare complete-block reuse and the partial extension with the same three workers. Each task uses the exact public text, ID arrays, sampling parameters and natural stopping policy in its [native control](../summary.md). Serial cases keep each directory together. Window cases interleave four questions from each directory, request `--prefix-window 8` and require replies in input order.

For score checks the [collector](commands.py) calls the actual argument parser and queue in process. It observes the actual command line and server worker affinity. It turns on sample and score traces and requests returned token IDs from the same completion endpoint. It checks the exact tokenizer output, sent IDs, completion ownership, effective cache counts, full-vocabulary score digests, sampled IDs, visible answer, length and stop. It also checks the number of consumed input lines before each reply, including the first immediate result and absence of reads beyond the full window.

Any timed comparison first requires matching scores and a positive median paired wall speedup in the corresponding resident HTTP control. The timing branch launches the uninstrumented command eight times in four pairs. The first arm in each pair is blocks, partial, partial, then blocks. Whole-command time includes Python startup, server launch, tokenization, generation, JSON processing and process exit. An arrival timestamp marks the read that contained the output newline, so several replies can share one timestamp. Timed stdout must exactly match the verified command output. Background file checks can warm the OS page cache. These small samples cannot establish cold-start performance.

## Offline verification

Use Python 3.11 or newer from the repository root. This checks the source patch against its [two compressed preimages](preimage.json.gz), all admitted console transcripts and the table. Use `--only NAME` to validate one capture or `--extract DIR` to recover the original JSON bytes.

~~~bash
d=results/desktop/batching/prefix-blocks/partial/qwen/cli
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/audit_cli.py"
~~~

## Recreate the study

First follow the [native build and score protocol](../README.md#rebuild-and-repeat), including the fields case when applicable. Use the same shell and keep its unmodified launcher export for the resident controls. This overlay needs no further native build. Supply the exact GGUF by linking the existing verified models directory.

~~~bash
d="$PWD/results/desktop/batching/prefix-blocks/partial/qwen/cli"
client="$work/cli"
mkdir -p "$client/build/linux/bin"
cp -R "$repo/scripts" "$repo/src" "$repo/tests" "$client/"
ln -s "$repo/models" "$client/models"
ln -s "$server" "$client/build/linux/bin/llama-server"
gzip -dc "$d/candidate.patch.gz" > "$work/client.patch"
(cd "$client" && git apply --check "$work/client.patch" && git apply "$work/client.patch")
python3 -BS "$d/audit_cli.py" --source "$client"
python3 -BS "$client/tests/test_partial_prefix.py"
python3 -BS "$d/test_driver.py" "$client"
profile=fields
common=(--repo "$client" --server-sha "$sha" --scores "$work/$profile.json")
taskset -c 0,2,4 python3 -BuS "$d/commands.py" proof "${common[@]}" --window \
    --out "$work/cli-$profile-window.json"
python3 -BS "$d/commands.py" check "${common[@]}" --window --out "$work/cli-$profile-window.json"
~~~

Use `profile=raw` or `profile=chat` for the other natural prompts. Omit `--window` on both commands and change the output path to keep the original sequence. The optional timing command requires the matching resident time report and an exact CLI proof.

~~~bash
taskset -c 0,2,4 python3 -BuS "$d/commands.py" time "${common[@]}" --window \
    --proof "$work/cli-$profile-window.json" --resident-time "$work/time-$profile.json" \
    --out "$work/time-cli-$profile-window.json"
~~~
