# Eight-slot raw text parity

[Results](summary.md) · [Build and HTTP measurements](../release/)

Each model receives the same 24 raw prompts in three separate
`scripts/batch_prompts.py` processes with 1, 4 and 8 slots. Each launch
loads repacked weights on CPUs 0, 2 and 4, with three workers and 256
positions per request. Each command uses `--raw`, so no chat template
is applied. This check records command output only. See the separate
HTTP study for vocabulary score comparisons and queue timing.

The UTF-8 input stream includes a repeated ledger with two different
final lookup keys, Japanese, Arabic, Korean, accented and decomposed
text, an emoji, embedded tabs and newlines, LF and CRLF line endings
and two whitespace-only lines. Some IDs are duplicated. Others differ
only by type or textual representation. Two omitted IDs exercise
physical line numbering across the blank lines. There are 13 distinct
prompt and cap combinations and 11 repeat occurrences. The total
output budget is 153 tokens per process, with per-line limits from
one to twelve and ordinary EOS enabled.

The driver checks the launch scripts, changed native sources, GGUF
and executable by SHA-256. It holds a file lock on the GGUF while
the commands run, checks file identity around every launch, and
requires clean exit and empty stderr. It checks the exact JSON Lines
bytes, response order, ID types, stop reasons and counts. All repeats
with the same text and limit must have identical replies. Each archive
stores the answers once, together with the observed byte counts and
hashes for each command.

## Verify offline

Use Python 3.11 or newer from the repository root. The verifier
recreates both the input queue and each command's output locally.

~~~sh
d=results/desktop/batching/eight/raw-commands
python3 -BS "$d/test_raw.py"
python3 -BS "$d/archive.py"
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/archive.py" --stdin
python3 -BS "$d/archive.py" --complete --stdout qwen3-0.6b
~~~

Add `--complete` to require captures from both models. To import fresh
original-build reports with matching file names and console logs into
a separate copy of the archive, use `archive.py --add`. A conflicting
previous capture is rejected.

## Reproduce on Linux

Use the sources from the [candidate build](../release/README.md) and
a matching server at `build/desktop/bin/llama-server` or
`build/linux/bin/llama-server`. Each model alias must identify one
local GGUF. A new build can have a different executable digest.
These commands also compare that build's replies with the recorded
streams.

~~~sh
src=.
server="$src/build/desktop/bin/llama-server"
if [ ! -f "$server" ]; then server="$src/build/linux/bin/llama-server"; fi
digest=$(sha256sum "$server" | cut -d' ' -f1)
out=$(mktemp -d)
run_raw() {
    alias_name=$1
    label=$2
    shift 2
    taskset -c 0,2,4 python3 -BuS "$d/run.py" "$alias_name" \
        --repo "$src" --binary "$server" --server-sha "$digest" "$@" \
        --reference "$d/raw/$label.json" --out "$out/$label.json" \
        > "$out/$label.log" 2>&1
}
run_raw qwen3-0.6b raw60-q3 &&
run_raw granite-moe raw60-granite &&
python3 -BS "$d/verify.py" --server-sha "$digest" "$out"/*.json
~~~

The [optional Python guard](guard.patch.gz) applies after the eight-slot
candidate. It rejects contradictory prefix metadata on an eight-slot
server. The original reports use the unmodified candidate. The patch
also adds a model-free test for each slot and four prefix selectors.
On a separate candidate checkout with this optional patch applied,
use `archive.py --source "$src" --guarded` to check source hashes.
To repeat the commands, choose another output directory and append
`--guarded` to each `run_raw` invocation and to `verify.py`.
