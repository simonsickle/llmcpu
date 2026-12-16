# Qwen3 0.6B chat with an 8,192-token context

[Original responses](raw/long94-chat-cache.json) · [Transcript](raw/long94-chat-cache.log) · [Independent server study](../serve/summary.md)

**Both launches answered `50%`** on the same 5,242-token input. The pair asks what share of cache misses the mixed mode in [the host-computation article](../../../experts.md) assigns to host computation. The introduction names upload, mixed and compute in that order and gives 0%, 50% and 100%. Each launch generated four IDs. Only the extended launch logged the paired, prefetch and long-range markers.

The launcher uses three workers, CPUs 0, 2 and 4, mapped Q8_0 weights, a 256-token microbatch and up to 32 output tokens. Each request starts in its own Linux process. Both use `LLMCPU_KV512=1` and `LLMCPU_KV512_PREFETCH=1`. Only the second requests `LLMCPU_KV512_LONG=1`. Each starts with an empty cache, the same question and the full document. Verification covers prompt and output counts, finish reasons, attention traces, text and visible output bytes. See the independent server comparison for full-vocabulary checks and timings.

## Verify without weights

Run from the repository root with Python 3.11 or newer. The commands recalculate the output digest, validate the pair and reproduce the original transcript.

~~~bash
set -euo pipefail
d=results/desktop/kv-wide/long/chat
(cd "$d" && sha256sum -c SHA256SUMS)
p="$d/raw/long94-chat-cache"
python3 -BS "$d/live.py" audit --out "$p.json" | cmp - "$p.log"
~~~

## Repeat

Use the [original source and server](../README.md) with `repo` pointing to the patched source export. Put the server at `build/linux/bin/llama-server` in that export and link its `models` and `results` directories to the checkout. The driver requires the original server digest. Later builds can run the example command directly.

~~~bash
set -euo pipefail
d=results/desktop/kv-wide/long/chat
export TMPDIR=${TMPDIR:-/tmp}
out=$(mktemp -d)
taskset -c 0,2,4 python3 -BuS "$d/live.py" run --source "$repo" --out "$out/pair.json" >"$out/pair.log" 2>&1
python3 -BS "$d/live.py" audit --out "$out/pair.json" | cmp - "$out/pair.log"
~~~

The extension command on Linux follows. Select a CPU mask that fits your hardware, or omit both masks.

~~~bash
LLMCPU_KV512=1 LLMCPU_KV512_PREFETCH=1 LLMCPU_KV512_LONG=1 \
  python3 scripts/local.py qwen3-0.6b \
  'According to the introduction, what percentage of cache misses does mixed mode assign to host computation? Give the percentage only.' \
  --context-file results/desktop/experts.md --ctx 8192 --threads 3 --batch-threads 3 \
  --steps 32 --ubatch-size 256 --weights mapped --mask 0x15 --batch-mask 0x15
~~~
