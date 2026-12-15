# One-shot GPT-OSS 20B command measurements

[Observed replies and timing summaries](summary.md) · [Scored requests](../integrated/) · [Directory fixture](../../../../document-alignment/staff.csv)

These runs compare `--recompute-prefix` with `--reuse-prefix` on the same
CPU binary and input order. Each launch starts a fresh Python process and
bundled server, loads the mapped GGUF, consumes the entire JSON Lines queue
and exits. Both arms process 256-token blocks with one 2,048-token slot,
three workers and CPU mask `0x15`. Timing one process per queue includes
startup and shutdown costs. Hashing the GGUF before the series can warm
the OS page cache, so absolute times do not estimate a cold disk read.

## Requests and checks

- **smoke** runs one untimed pair on three ordinary chat requests capped
  at four outputs each. This checks the actual GPT-OSS chat template,
  prompt tokenizer, queue, response serialization and exit status.
- **raw** submits five directory lookups with unequal suffixes after 42
  fictional entries. The shared prefix covers two complete 256-token
  blocks. The output limit is eight tokens per reply.
- **chat** submits three arithmetic questions after 20 fictional entries.
  These use the normal chat template, share one complete block, and
  allow natural EOS within 96 outputs per reply.

The [fixture generator](../integrated/cases.py) supplies the same text
to both experiments. Before measuring either full queue, the driver
revalidates the corresponding integrated score record for this binary.
That check includes all prediction score rows, token IDs, decoded text,
stops and cache accounting for the original, recomputed and reused
paths. It requires the expected prefix credit on every eligible request.

The CLI itself emits answer strings and counts. It checks slot metadata
and the cache and prompt counts returned by the server. It exposes no
per-token scores. Every launch must produce the same byte sequence,
including JSON field order, IDs, replies, stops, prompt and generated
lengths, escaping and final newline. Chat must additionally match the
scored responses, lengths and stops. The raw score control fixes the
length by ignoring EOS, while both commands permit EOS. The table shows
which visible replies match the scored control. These are comparisons
of execution behavior, independent of answer quality.

## Timing

The driver starts a monotonic clock before spawning Python, feeds stdin
while draining both pipes, and timestamps each read containing a complete
reply. It rejects coalesced replies, out-of-order times, nonempty stderr
and nonzero exits. Each interval has its own paired comparison.

| Interval | Boundaries |
|---|---|
| command | Process launch through completion, including server teardown |
| first | Launch through the first complete JSON line |
| last | Launch through the last complete JSON line |
| following | First complete reply through the final complete reply |

The first and last clocks measure complete answers. No token-level
latency is inferred from these reads. Four pairs use AB, BA, BA, AB,
where A recomputes and B reuses. An optional eight-pair run adds BA,
AB, AB, BA. Each four-launch block contains one pair of each order.
The paired ratio is the median of the individual A/B wall-time ratios.
The two order splits take separate medians. Each block ratio divides
the sum of both A times by the sum of both B times. A win means B took
less time in that pair. Ratios describe this CPU and workload only.

## Verify without inference

From the repository root, use Linux Python 3.11 or newer.

```sh
study=results/desktop/batching/prefix-blocks/gpt-oss/commands
python3 -BS "$study/test_commands.py"
python3 -BS "$study/archive.py"
(cd "$study" && sha256sum -c SHA256SUMS)
```

The archive check reconstructs each input and output, validates the
referenced score proofs, checks every launch against the transcript
and recomputes every time comparison independently. Add `--complete`
to require all three profiles. Use `--stdin raw` or `--stdin chat` to
emit a recorded input queue.

## Run on a matching source and server

Use the [integrated source manifest](../integrated/source.json),
the matching server in `build/desktop/bin` or `build/linux/bin`, and
exactly one `gpt-oss-20b-MXFP4.gguf` under `models` or
`~/.lmstudio/models`. The driver verifies the GGUF SHA-256 once per
series under a nonblocking exclusive file lock. It verifies source
and executable hashes and checks file identities and driver affinity
before and after each launch. The executable and measurement-driver
hashes are in each archived report.

```sh
out=$(mktemp -d)
src=.
proof="$study/../integrated/raw"
run_queue() {
    name=$1
    shift
    taskset -c 0,2,4 python3 -BuS "$study/run.py" "$name" --repo "$src" "$@" \
        --out "$out/oss-cli58-$name.json" > "$out/oss-cli58-$name.log" 2>&1
}
run_queue smoke &&
run_queue raw --proof "$proof/ossblocks58-directory.json" --pairs 4 &&
run_queue chat --proof "$proof/ossblocks58-chat.json" --pairs 4
```

A later standard build can change the executable hash. To compare
its CLI output against these reports, keep the pinned launcher scripts
and model, start with a new output directory, and pass the rebuilt hash
for **untimed** repeats. A different binary needs its own scored evidence
before timing.

```sh
out=$(mktemp -d)
server="$src/build/desktop/bin/llama-server"
if [ ! -f "$server" ]; then server="$src/build/linux/bin/llama-server"; fi
digest=$(sha256sum "$server" | cut -d' ' -f1)
run_queue smoke --server-sha "$digest" &&
run_queue raw --server-sha "$digest" &&
run_queue chat --server-sha "$digest" &&
python3 -BS "$study/archive.py" --complete --server-sha "$digest" --repeat "$out"/*.json
```
