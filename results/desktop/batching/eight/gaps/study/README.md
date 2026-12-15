# Can separated slots decode together?

[Results](summary.md) · [Native patches and build receipts](../) · [Original eight-slot candidate](../../release/)

Eight independent requests often finish at different times. If slots
0, 2 and 4 remain active, the original scheduler executes three separate
continuation graphs. Both experimental designs can combine these
requests. Only the rows design can also combine 0, 2 and 5 into one
graph.

| Build | Eligible continuation IDs | Purpose |
|---|---|---|
| `strides62` | Increasing arithmetic progression | Test a fixed distance between active streams |
| `gaprows62` | Any strictly increasing group | Earlier rows pilot |
| `gapsafe62` | Any strictly increasing group | Rows v3 with a narrower scope for graph reservation |

Each build has its own SHA-256, patch, source fingerprints and complete
one-slot reference. The rows pilot and v3 share the marker name
`rows`. Their evidence is kept separate. Only the stride and v3
builds are eligible for paired timing here.

## Score comparisons

Each trial starts three fresh CPU servers on the same binary and GGUF.
The first has one slot. Both other servers use the eight-slot policy,
first with `LLMCPU_SLOT_GAPS` absent and then with it set to `1`.
The launcher injects the selector after sanitizing inherited environment
variables. It checks the actual server arguments and model, CPU affinity,
slot configuration, binary hash, GGUF hash, file identities and the
effective test controls.

The servers use three workers on Linux CPUs 0, 2 and 4, repacked
weights, no GPU layers, 256 positions per slot and no prefix reuse.
The normal CPU measurements use AVX-512 VNNI. The AVX2 controls disable
VNNI and AVX-512 on this same host. Prompts are tokenized on each server
and trimmed or repeated to fixed lengths. All completions use greedy
decoding with EOS ignored. This controls the work after each client
joins. It does not measure typical chat lengths or answer quality.

* A barrier starts each wave. The smoke test exercises slots 0/2/4,
  0/2/5 and 2/3/6, with an identical isolated probe before and after.
  The full test includes edge slots 0/7, interior slots 2/5, alternating
  groups, irregular groups of up to seven, and starts with all eight
  slots active in one wave.
* In the replacement wave, slot 2 finishes after two IDs and receives a
  fresh request while other slots are still generating. The full
  comparison also submits a 257-token prompt and requires a context
  error. Its three long valid requests reserve two spare positions each.
  The largest observed valid output position is 252, zero based.
* In the full test, all eight slots receive separate warm-up probes,
  then reset probes in reverse order. Their rows are included in the
  score totals. The two controls and the candidate must match every
  streamed ID and every SHA-256 over a complete FP32 vocabulary row
  on every request. Each row has 151,936 values on Qwen3 0.6B and
  49,155 values on Granite.
* The trace must specify each noncontiguous generation graph's complete
  list of slot IDs immediately before the ordered projection marker.
  The verifier checks the ID ordering, first position, score owners,
  lengths, wave boundaries and per-slot token history. It rejects a
  non-arithmetic stride, unexpected gap labels in a control, split
  prompts, reused slots with unfinished histories and missing score
  rows. A changed output records the row differences through the first
  changed token separately, since later histories can diverge.

See [the fixture definitions](cases.py) for every request and
[the offline score checker](verify.py) for the coverage requirements.

## Paired timing

Timing requires a passing full score file for that executable, model,
worker configuration and source. Both eight-slot modes disable
test-only ID and score tracing. Each process receives eight warm-ups
and eight reset probes outside the measured intervals. All measured
HTTP output IDs must again match the scored one-slot reference.

| Interval | Requests | Prompt IDs | Output IDs | Layout |
|---|---:|---:|---:|---|
| Sparse | 21 | 457 | 190 | Seven successive waves with no adjacent slots |
| Contiguous | 8 | 177 | 73 | Starts with all eight slots, with unequal completion lengths |
| Refill | 5 | 77 | 67 | Slots 0/2/5/7, with a second request on slot 2 |

The client clock runs from release of the first barrier through receipt
of the last complete HTTP response in that interval. It includes
inter-wave coordination and excludes server startup, tokenization,
warm-up, reset and metrics reads. Each request also records its own
start, first ID, last ID and end. The refill check requires the
replacement's first ID while an earlier request on another slot still
has output pending. The contiguous workload can develop gaps when
short requests finish.

A means the flag is unset. B means it is enabled. Six pairs run in
the order AB, BA, BA, AB, BA, AB. Both launches in a pair see the same
payload and order. Each successive pair of pairs rotates which
workload goes first and the starting sparse wave. With six pairs,
each workload appears in each position with either launch order.
The driver also supports four or eight balanced pairs.

Each wall ratio divides A by B within one pair. The summary reports
the median ratio and separate medians by first arm. Each four-launch
ratio divides the sum of the two A intervals by the sum of the two
B intervals in one balanced block. The [index](captures.json) includes
all ratios, counts, order splits and per-request latency summaries.
The samples are specific to these synthetic queues and this CPU host.

## Verify the archive

Run the following from the repository root with Python 3.11 or newer.
The checks need no server or model files.

~~~sh
d=results/desktop/batching/eight/gaps/study
python3 -BS "$d/archive.py"
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS -m unittest discover -s "$d" -p 'test_*.py'
~~~

Add `--complete` for both models, both pilot designs, the v3 checks,
the two v3 AVX2 controls and four timing series. To inspect one record,
use `--only` with its filename stem. Each compressed JSON report
has the matching console log beside it. The verifier reconstructs
both byte streams and checks the release patch, executable identity
and referenced full score record for any clock series.

## Repeat on a matching build

Follow the [build instructions](../README.md) for one candidate in
a separate source directory. For example, with `src` pointing at the
v3 checkout, run the following commands on Linux.

~~~sh
out=$(mktemp -d)
server="$src/build/linux/bin/llama-server"
sha=$(sha256sum "$server" | cut -d' ' -f1)
python3 -BS "$d/../native.py" --tag gapsafe62 --source "$src"
taskset -c 0,2,4 python3 -BuS "$d/run.py" rows qwen3-0.6b full \
    --repo "$src" --binary "$server" --server-sha "$sha" --out "$out/full.json"
python3 -BS "$d/verify.py" "$out/full.json" --server-sha "$sha" --repo "$src"
taskset -c 0,2,4 python3 -BuS "$d/timing.py" --proof "$out/full.json" \
    --repo "$src" --binary "$server" --pairs 6 --out "$out/time.json"
python3 -BS "$d/clockcheck.py" "$out/time.json" --proof "$out/full.json"
~~~

Use `stride` for its corresponding build, `granite-moe` for the second
model or `smoke` for the shorter score test. The model must be locally
available under the same alias. Add `--avx2` to the score command for
the fallback check. A fresh build may have a different executable
digest. Use the standalone score and clock checkers to evaluate it.
The original archive accepts only reports from its recorded builds.
