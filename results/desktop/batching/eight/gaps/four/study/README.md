# Four active CPU streams with holes in the queue

[Measurements](summary.md) · [Candidate and native checks](../README.md) · [Request definitions](work.py)

A four-slot server often has two or three active requests after the
first response finishes. With only slots 1 and 3 active, the original
scheduler submits each continuation separately. The experimental
setting processes both in one ordered graph. This study checks the
outputs and measures when grouping pays off on the tested CPU.

## What the proof covers

Each report starts six fresh CPU servers. For each of 256 and 512
positions per slot, the reference uses one slot, the control uses four
slots with the exact policy and the experiment uses the same exact
policy plus `LLMCPU_SLOT_GAPS=1`. The driver verifies the effective
arguments, context sizes and environment after server setup. Both
parallel arms use four independent streams, three workers on Linux
CPUs 0, 2 and 4, no GPU layers, no prompt cache and no context shifts.

The model set is Qwen3 0.6B Q8_0 and Granite MoE Q4_K_M. Repacked
weights use conventional loading. Mapped runs request memory mapping,
disable repacking and enable demand paging. The automatic CPU profile
must dispatch AVX-512 VNNI kernels. The AVX2 profile disables both
AVX-512 and VNNI on the same machine. Each profile has its own serial
references. Equality across different weight or instruction layouts
is reported separately from equality within one profile.

* Four isolated probes warm the slots. They run again in reverse
  order at the end and must reproduce the same IDs and FP32 row
  hashes. The one-slot server runs the same number of probes.
* The driver then exercises every nonempty four-bit occupancy mask.
  It requires an actual generation graph with exactly those owners
  in each of the 15 waves on the indexed server. Unequal prompt and
  output lengths change the active set as requests finish. The
  measured masks include the five separated groups 0/2, 0/3, 1/3,
  0/1/3 and 0/2/3. Each worker starts at a shared barrier. These
  fixed workloads trim or repeat tokenized inputs, use greedy tokens
  and ignore EOS to control the amount of work.
* On 512-cell servers three additional waves send eight longer
  requests. Slots 1 and 3 start with 248 prompt IDs each and request
  11 more. At least one of the two streams must use an indexed
  graph at zero-based position 255. The next waves start with
  247/250/248 tokens on 0/1/3 and 246/248/251 on 0/2/3. This
  staggers their arrival at 256. The final graph family skips slot
  1 after its preceding request crossed the boundary.
* Eight short, independently templated chats with ordinary EOS use
  a shared work queue. Each client takes the next waiting request
  when its answer finishes. At least one refill must start on a
  previously used slot while a different request is still generating.
  Both EOS and output-limit stops must occur.

Every sampled token has a SHA-256 digest of its complete FP32
pre-sampling logit row. The offline checker follows slot histories
and requires the exact prompt position, vocabulary width, slot owner,
ordered projection and generation position for every digest. At
position 256 and above every observed score row must occupy a
singleton graph. The trace checks only executed graph ownership
and positions. The [separate native fixtures](../README.md) test
the physical column calculations and allocator checks.

Each parallel reply must match its one-slot reference on every
generated token and score digest. Natural chats also compare the
response text digest, stop reason, cap and length. All requests in
the shorter context must agree with the same requests on the
512-cell reference. The 512-cell boundary requests compare to the
512-cell reference only. The raw transcripts retain the original
tokens, application-visible text digests for chats, diagnostics,
dispatch and console output. These comparisons check preservation
of model outputs. They say nothing about answer quality.

## Paired clocks

A complete passing six-launch proof is required for the same model,
executable, sources, CPU settings and weight layout. Each pair
starts two new four-slot servers. The first arm alternates within
each two-pair block, and the interval order rotates between blocks.
The test disables diagnostic ID and score logging. It rechecks all
HTTP token IDs and natural chat text digests against the corresponding
one-slot reference. Each server runs four warm-up probes before timing
and four reset probes afterwards.

| Interval | Requests | Scope |
|---|---:|---|
| Sparse | 12 | Five separated masks, 162 prompt IDs and 84 generated IDs |
| Contiguous | 4 | All slots start together, 58 prompt IDs and 23 generated IDs |
| Natural | 8 | Templated questions with ordinary EOS, output limits and live refills |

A larger physical cache can affect early-position performance. The
clock workloads intentionally use the same short requests at both
capacities. The boundary crossings remain in the correctness proof.

The interval clock begins at its first client barrier and ends after
the last HTTP response is parsed and validated. It includes the
gaps between fixed waves. Prompt formatting, tokenization, server
startup, probes and counter reads are outside each interval. The fixed
waves stream output tokens. Natural requests use non-streaming HTTP.
Per-request latency begins at HTTP submission, excluding queue wait.
Every request has a start and end timestamp relative to its interval.
For natural chats, timed refills count new submissions on reused slots
while another HTTP request is open.

The [index](captures.json) retains the per-request paired latencies,
ratios, launch-order splits, block ratios, calls, throughput and wins.
A block ratio divides total default wall time by total indexed wall
time in two opposite-order pairs. A median of paired ratios need
not equal the ratio of launch medians. A small number of runs on
one host is a limited sample. Compare both launch orders and the
individual workload results before drawing conclusions.

## Verify offline

Run from the repository root with Python 3.11 or newer. No model,
compiler or running server is needed.

~~~sh
d=results/desktop/batching/eight/gaps/four/study
python3 -BS "$d/test_four.py"
python3 -BS "$d/test_archive.py"
python3 -BS "$d/archive.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

Use `archive.py --scores` to require all eight model, layout and ISA
combinations. Use `--complete` to additionally require six automatic
dispatch timing pairs at both capacities in all four model and weight
combinations. Use `--only` followed by a report label for a targeted
replay. The importer accepts `--add` with original JSON files and
neighboring console logs in a separate archive copy. It checks the
server and source against the parent build receipt and rejects any
attempt to replace a previously imported stream.

## Reproduce on Linux

Build the [four-slot candidate](../README.md) and make the model
aliases available. Continue in the same shell with `d` pointing to the
`four` directory and `src` to the rebuilt source. The commands below
capture both context sizes for one proof profile and time the larger
capacity. To test other layouts change the model, weights or ISA
arguments. Keep the same executable for proofs and clocks.

~~~sh
study="$d/study"
binary="$src/build/linux/bin/llama-server"
hash=$(sha256sum "$binary" | cut -d' ' -f1)
out=$(mktemp -d)
model=qwen3-0.6b
weights=repack
isa=auto
taskset -c 0,2,4 python3 -BuS "$study/bench.py" scores "$model" "$weights" "$isa" \
    --repo "$src" --binary "$binary" --server-sha "$hash" --out "$out/scores.json" \
    >"$out/scores.log" 2>&1 &&
python3 -BS "$study/audit.py" "$out/scores.json" &&
taskset -c 0,2,4 python3 -BuS "$study/bench.py" time "$model" "$weights" "$isa" \
    --repo "$src" --binary "$binary" --server-sha "$hash" --pairs 6 --ctx 512 \
    --proof "$out/scores.json" --out "$out/time.json" >"$out/time.log" 2>&1 &&
python3 -BS "$study/audit.py" "$out/time.json" --proof "$out/scores.json"
~~~
