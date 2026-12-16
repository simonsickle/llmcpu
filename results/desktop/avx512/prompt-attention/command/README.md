# Timing an entire Qwen3 article question

[Results](summary.md) · [Report identities](captures.json) · [Recorded inputs](after.sha256)

How much sooner can a reader see the answer in a terminal? A runs [the command-line client](../../../../../scripts/local.py) with the original CPU settings. B adds `--tuned-ops`. All other arguments are identical. Each command reads the same [article](../../../experts.md) and asks what percentage of cache misses mixed mode assigns to host computation.

The [driver](chat.py) uses the same Qwen3 0.6B Q8_0 file and CLI arguments as the [manual switch check](../../../kv-wide/long/chat/README.md). A successful reply must match that check and the [earlier preset](../../../kv-wide/four/preset/README.md), including the visible bytes `50%` and a newline, normal stop, 5,242 input tokens, zero cached input tokens and four generated tokens. These check answer identity on one question. Separate server tests compare full vocabulary scores.

## Scope and clocks

Each command launches Python and a fresh server. The driver sets only the command reporting switch, without score tracing or inherited operator settings. Generation is greedy. Both arms use mapped weights, three workers, Linux CPU IDs 0, 2 and 4, an 8,192-token context and a 256-token microbatch. Both must report the AVX-512 VNNI Q8 matrix path. A must omit the optional attention markers. B must report both paired decoding and prompt acceleration. The archive records the exact enabled features and their status lines.

- **Launch to process exit** starts just before creating the client process and ends after collecting its output and exit status. It includes model setup, generation and shutdown.
- **Launch to first stdout byte** ends when the driver reads the first byte of the visible answer through an unbuffered pipe. It includes process startup and pipe delivery. A byte arrival can lag a server token.
- **Request to first output event** uses the client's timestamp of the first streamed content or reasoning event. **Request to first visible event** uses the first nonblank answer text. Both start at the chat request after setup.
- **Server prompt processing** uses the server's `prompt_ms` for all 5,242 input tokens.

The preliminary AB pair checks output and dispatch. Its timings are excluded. Timing requires its exact JSON bytes and uses four sequential pairs in AB, BA, BA, AB order. File hashes are checked before and after each phase outside the command clocks. The OS can retain weight pages, so this is a fresh-process measurement with a warmed file cache. The experiment does not measure cold disk reads or GPU throughput.

## Verify without a server or weights

From the repository root, use Python 3.11 or newer. Add `--complete` to the collector to require all four timed pairs. It replays both previous CLI reports and the archived transcripts before checking the timing summary.

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/command
python3 -BS "$d/test_chat.py" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat on the original Linux build

Set `source` to the matching source export containing the scripts, article, pinned model and recorded `build/linux/bin/llama-server`. The manifest overlays the changed files on the earlier preset's script hashes. The driver checks the model, article and binary separately. Run these commands without competing work. The controller flags specify **expected** dispatch. Only the launcher selects the operations.

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/command
index="$d/captures.json"
server=$(python3 -BS -c 'import json,sys; print(json.load(open(sys.argv[1]))["server"])' "$index")
flags=(--pins "$d/after.sha256" --server-sha "$server")
if python3 -BS -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["pack"])' "$index"; then
    flags+=(--pack)
fi
if python3 -BS -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["mask"])' "$index"; then
    flags+=(--uniform-mask)
fi
out=$(mktemp -d)
controller=(taskset -c 0,2,4 python3 -BuS "$d/chat.py")
"${controller[@]}" preflight --source "$source" "${flags[@]}"
"${controller[@]}" check --source "$source" "${flags[@]}" --out "$out/cli99-check.json" \
    >"$out/cli99-check.log" 2>&1
"${controller[@]}" time --source "$source" "${flags[@]}" --proof "$out/cli99-check.json" \
    --out "$out/cli99-time.json" >"$out/cli99-time.log" 2>&1
python3 -BS "$d/chat.py" audit "${flags[@]}" --out "$out/cli99-check.json" >"$out/check.audit"
python3 -BS "$d/chat.py" audit "${flags[@]}" --proof "$out/cli99-check.json" \
    --out "$out/cli99-time.json" >"$out/time.audit"
cmp "$out/check.audit" "$out/cli99-check.log"
cmp "$out/time.audit" "$out/cli99-time.log"
~~~

The [collector](collect.py) accepts one check and one timing report with their adjacent console logs. It refuses to replace an existing record. Use `--compare DIR` to require byte identity with the original capture files. A fresh run has its own clock readings.
