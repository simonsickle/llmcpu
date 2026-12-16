# Scheduling a final partial prefix window

[Paired command timings](summary.md) compare a full window of eight with a final partial window of 16 on both models. The tables include time to each answer and time to process exit.

On eight interleaved directory prompts, **ending the queue before the window filled saved one more 256-token block on both models**. The client could release the second answer after four completions, down from six. The third and fourth answers needed one additional completion each. These counts describe service order and prompt work. The score runs did not measure elapsed time.

The [experimental patch](candidate.patch.gz) changes the Python queue and tests. It leaves the CPU server and the default input-order mode intact. The comparison uses the [same mapped AVX-512 VNNI server](../rebuild/README.md) and [public fictional directories](../scores/questions.py) as the earlier eight-row window study. All twelve launches passed the score and delivery checks.

| Model | Width | Reused prompt IDs | Evaluated prompt IDs | Evaluated through answer two | Fixed FP32 values | Natural FP32 values |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 0.6B Q8_0 | 8 | 5,120 | 3,588 | 3,459 | 9,723,904 | 9,723,904 |
| Qwen3 0.6B Q8_0 | 9 or 16 | 5,376 | 3,332 | 2,050 | 9,723,904 | 9,723,904 |
| Granite 1B A400M Q4_K_M | 8 | 5,120 | 4,486 | 4,155 | 3,145,920 | 2,998,455 |
| Granite 1B A400M Q4_K_M | 9 or 16 | 5,376 | 4,230 | 2,450 | 3,145,920 | 2,998,455 |

The two partial widths ran independently. Score counts are per launch. The fixed control generated eight IDs per request with EOS masked. With natural stops, Qwen generated 64 IDs and Granite generated 61. Granite reached EOS on the fifth sample of the Ingrid request. Every natural command response, count and finish reason matched the [earlier CLI output](../commands/summary.md) byte for byte. Each full FP32 vocabulary vector was compared by SHA-256 before sampling, including the EOS step. A fixed mask can select a different ID at natural EOS. Only samples sharing the same history are directly comparable between modes.

| Model | Evidence | Console |
|---|---|---|
| Granite | [Compressed original JSON](raw/tail63-proof-granite-moe.json.gz) | [Log](raw/tail63-proof-granite-moe.log) |
| Qwen3 | [Compressed original JSON](raw/tail63-proof-qwen3-0.6b.json.gz) | [Log](raw/tail63-proof-qwen3-0.6b.log) |

## When EOF matters

The first row of each window is served and emitted before requesting a second row. A full window could have a successor, so it retains the previous algorithm and keeps both endpoints fixed. This preserves the exact cross-window cache transition. The client never reads a ninth request to decide how to handle a full window of eight.

When the existing bounded read returns fewer rows than requested, the input has ended. The last request is now free to move. The [candidate](candidate/scripts/batch_prompts.py) chooses the deepest remaining match in complete, nonterminal 256-token blocks. A tie goes to the earliest unserved input ordinal. Only one prompt history is retained. An answer is emitted after all earlier answers are ready, even when user IDs repeat.

This distinction matters for pipes. A width of 9 or 16 for eight requests requires a closed input or an EOF indication. A producer that leaves the pipe open may wait indefinitely after the first answer. The client still reads at most the configured number of nonblank requests per window.

| Width | Execution order, zero-based | Completions needed before each output |
|---|---|---|
| 8 | 0, 3, 6, 2, 5, 1, 4, 7 | 1, 6, 6, 6, 7, 7, 7, 8 |
| 9 or 16 | 0, 3, 6, 1, 4, 7, 2, 5 | 1, 4, 7, 7, 7, 8, 8, 8 |

## Exact bound and tradeoffs

For every distinct proper block prefix, let its group contain all prompts that continue beyond that boundary. A group of m requests appearing in r contiguous runs contributes m − r hits. At least one run is necessary. The prefix groups are nested or disjoint. Finishing the deepest current group before leaving it visits each group in a single run when only the first row is fixed. This reaches the sum of m − 1 over all groups. The first and last rows in the original width-eight fixture belong to a common prefix that excludes two other rows. Fixing both endpoints forces that group into two runs and costs exactly one hit.

Among maximum-hit orders, serving the earliest outstanding ordinal in tied groups prioritizes earlier output. Every optimum must keep each group together. Once the first row's group is finished, choosing a different sibling group ahead of the one containing the lowest missing ordinal can only postpone that ordinal. Apply the same rule inside each group. [Independent enumeration](frontier.py) finds 24 maximizing orders out of 5,040 and confirms the earliest output ranks shown above. Serving the second row in position two or three would cap reuse at 4,608 IDs on this queue.

The benefit depends on input order. For a short sequence A, B, A with two matching A prompts, serving A, A, B gains one hit but delays B. [All 560 arrangements](layouts.py) of three A, three B and two C documents with this fixture's overlap pattern give the following service-rank changes against the fixed-endpoint planner. Each arrangement counts once. This is a combinatorial test, with no assumptions about typical user frequencies.

| Extra reused IDs | Second earlier | Same rank | Second later |
|---:|---:|---:|---:|
| 0 | 40 | 200 | 0 |
| 256 | 60 | 60 | 60 |
| 1,024 | 0 | 20 | 120 |

A separate [offline alternative](protect.py) forbids new requests from preceding the second answer. In this enumeration it advances the second answer in 100 arrangements and delays it in zero, gaining 260 blocks over all 560 arrangements. The measured unrestricted rule gains 740. The alternative did not direct the recorded launches.

## Verify offline

Run from the llmcpu repository root with Python 3.11 or newer. The [archive check](archive.py) reads the [manifest](manifest.json), verifies original and compressed bytes, rebuilds the console output, and replays the [independent checks](protocol.py). The width-eight fixed traces must also match the earlier rebuilt server. To recover the original JSON files, add `--extract` and a new directory.

~~~bash
d=results/desktop/batching/prefix-blocks/window/tail
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/archive.py"
python3 -BS "$d/layouts.py"
for model in qwen3-0.6b granite-moe
do
    python3 -BS "$d/frontier.py" "$model"
    for case in proof negative time
    do
        python3 -BS "$d/test_proof.py" "$model" "$case"
    done
done
~~~

## Repeat with the original launcher and a rebuilt server

Use the unmodified prefix-window export described in [the parent rebuild instructions](../rebuild/README.md#rebuild) as `repo`. Its helpers and model files are required. The collector imports this directory's candidate queue before the export's scripts. Leave the export unchanged. The [patch receipt](candidate.json) and [generator](prepare.py) identify the exact changes. The patch hash in the receipt covers the decompressed bytes. Use a fresh directory for every set of captures.

~~~bash
set -e
d=results/desktop/batching/prefix-blocks/window/tail
repo="$work"
out=$(mktemp -d)
python3 -BS "$d/prepare.py" --repo "$repo"
gzip -dc "$d/candidate.patch.gz" | patch --batch --dry-run --fuzz=0 --directory="$repo" -p1
PYTHONPATH="$repo/scripts" python3 -BS "$d/candidate/tests/test_prefix_window.py"
PYTHONPATH="$repo/scripts" python3 -BS "$d/candidate/tests/test_prefix_tail.py"
sha=$(sha256sum "$repo/build/linux/bin/llama-server" | cut -d' ' -f1)
export TMPDIR=/dev/shm OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for model in qwen3-0.6b granite-moe
do
    taskset -c 0,2,4 python3 -BuS "$d/collect.py" proof "$model" --repo "$repo" \
        --server-sha "$sha" --out "$out/proof-$model.json"
    python3 -BS "$d/collect.py" check --server-sha "$sha" --out "$out/proof-$model.json"
done
~~~

The [collector](collect.py) runs the real argument parser, bounded input iterator, tokenizer, planner and ordered output path in process. It starts a separate server per mode and width. It adds token and score tracing, requests token IDs in both modes and replaces the completion call only for fixed-budget scoring. The natural mode uses the candidate's ordinary completion checks. Both modes verify the request, reply, slot trace, CPU dispatch, position, history, score and output bytes. The archived fresh controls supply exact prior token IDs. These tests cover only these prompts, builds and worker counts.

An optional timing pass requires a passing proof for the same model, scripts and executable. It starts eight ordinary CLI processes in four width-8 versus width-16 pairs ordered AB, BA, BA, AB. The [original pipe timer](../commands/run.py) records complete-command time and the first read containing each answer's newline. There is no score tracing in timed commands.

~~~bash
for model in qwen3-0.6b granite-moe
do
    taskset -c 0,2,4 python3 -BuS "$d/collect.py" time "$model" --repo "$repo" --server-sha "$sha" \
        --proof "$out/proof-$model.json" --out "$out/time-$model.json"
    python3 -BS "$d/collect.py" check --server-sha "$sha" \
        --proof "$out/proof-$model.json" --out "$out/time-$model.json"
done
~~~
