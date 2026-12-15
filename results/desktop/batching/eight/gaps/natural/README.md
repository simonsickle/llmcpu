# Does grouping separated slots help short chats?

[Results and individual request latencies](summary.md) · [Native build](../gapsafe62/) · [Fixed workloads](../study/)

This test sends 32 independent user turns through a queue with eight
clients. Each client owns a slot. After a response it takes the next
waiting question. Ordinary EOS remains enabled, with per-question
limits between 7 and 32 output tokens. The first 16 questions repeat
the earlier eight-slot chat workload. The rest add languages, code,
arithmetic, Unicode and constrained answers. See the [complete input
list](check.py).

## Controls

Each case starts fresh with the model's chat template, no reasoning,
greedy generation, seed 1 and no prompt cache. The test submits the
tokenized template to the non-streaming HTTP completion endpoint.
This reproduces a short chat request after formatting. Repacked
CPU weights, AVX-512 VNNI, three workers on logical CPUs 0, 2 and 4
and 256 context positions per slot are held fixed.

The score capture starts three servers from the same executable. The
reference processes the queue serially. Two others use the eight-slot
scheduler, first with the gap selector absent and then with
`LLMCPU_SLOT_GAPS=1`. All 32 requests must match the reference
on generated token IDs, stop reason, length, SHA-256 of response text
and SHA-256 of every complete FP32 pre-sampling logit vector. Both EOS
and limit stops must occur. Every client also runs an identical probe
before the queue and after it in reverse order. These probes check
reuse across all eight slots, including their full score rows.

For each continuation graph the verifier reconstructs the owners from
the trace and checks per-slot prompt lengths, positions and vocabulary
widths. A separated group has to identify every slot in strictly
increasing order before the projection marker. The verifier requires
a real separated graph in the experimental arm, active refills in
both parallel arms and matching server counters for the queue.

## Clocks

Timing requires a verified, complete score report for this queue,
model, binary, code and configuration. Both arms remove test-only
ID and score logging. Every timed answer and each untimed probe must
again match the serial answer, including token IDs, visible text digest
and stop. No logit hashes are collected during timing.

* Both arms of each pair receive the same question order. Consecutive
  pairs swap which arm goes first, then the queue rotates by five
  questions after each two-pair block. Each launch starts a fresh
  server, formats and tokenizes the chats and runs eight probes before
  the measured interval.
* Queue wall time starts at the eight-client barrier and ends with the
  last validated response. Per-request wait runs from the barrier to
  HTTP submission. Request latency runs from submission through receipt,
  JSON parsing, validation and hashing. Completion time includes both
  wait and latency. The raw records store start and end nanoseconds
  relative to the barrier for every question. These intervals exclude
  server startup, formatting, tokenization, the probes and metrics
  collection.
* Live refills in the score run are counted on native graphs while a
  different stream remains active. During timing they count HTTP
  submissions on reused clients while another request remains open.
  Dynamic slot assignments can differ across launches.
* The summaries report launch medians and medians of within-pair
  ratios. Capture records include every ratio, win count, both
  launch-order splits and ratios over the two pairs in each block.
  A small number of rotations on one CPU cannot establish how other
  workloads, hardware or queue depths behave. Output agreement checks
  preservation of this model's answers. It does not evaluate their
  quality.

## Verify without models

Use Python 3.11 or newer from the repository root. The archive includes
compressed reports and console logs, an index and checksums. It reads
the original build receipts in the parent directory and the matching
[study helpers](../study/).

~~~sh
d=results/desktop/batching/eight/gaps/natural
python3 -BS "$d/test_natural.py"
python3 -BS "$d/publish.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

Add `--complete` to require both models with their paired timing reports.
Use `--only` followed by a capture label to recompute a selected result.
The importer accepts `--add` followed by original JSON reports with adjacent
`.log` transcripts in a separate copy. Existing originals must agree byte
for byte.

## Repeat on Linux

Prepare the [gapsafe62 source and server](../README.md) and both
model aliases. Keep the study and natural directories side by side.
A local rebuild may have a different executable digest. Keep the
same rebuilt binary for all three score launches and both arms of
each timing pair. Continue in the same shell after the parent build
instructions, with `d` pointing at the gaps directory and `src` at
the rebuilt source.

~~~sh
d="$d/natural"
binary="$src/build/linux/bin/llama-server"
hash=$(sha256sum "$binary" | cut -d' ' -f1)
out=$(mktemp -d)
run_queue() {
    model_name=$1
    short_name=$2
    score="$out/gapchat62-$short_name-scores"
    time_report="$out/gapchat62-$short_name-time6"
    taskset -c 0,2,4 python3 -BuS "$d/bench.py" scores "$model_name" \
        --repo "$src" --binary "$binary" --server-sha "$hash" \
        --out "$score.json" >"$score.log" 2>&1 &&
    python3 -BS "$d/check.py" "$score.json" &&
    taskset -c 0,2,4 python3 -BuS "$d/bench.py" time "$model_name" \
        --repo "$src" --binary "$binary" --server-sha "$hash" --pairs 6 \
        --proof "$score.json" --out "$time_report.json" >"$time_report.log" 2>&1 &&
    python3 -BS "$d/check.py" "$time_report.json" --proof "$score.json"
}
run_queue qwen3-0.6b q3 && run_queue granite-moe granite
~~~
