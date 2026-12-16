# Qwen3 4B prompt attention in a fresh process

[Measurements](summary.md) · [Capture hashes](captures.json) · [Launcher change](release.patch.gz) · [Changed files](after.sha256)

This test isolates the extra work saved during prompt processing when four queries already share each key/value head in two pairs during decoding. Each command asks Qwen3 4B Instruct 2507 Q4_K_M for three field names in the [RowForecast article](../../../../row-forecast.md). The [earlier 4B launcher check](../../../../kv-wide/four/launcher/README.md) fixes the exact question, input file, model, command arguments and expected output. The [driver](chat.py) replays that check and requires 3,264 uncached prompt tokens, eight generated tokens, a normal stop and the exact reply `oak, ash, birch` followed by a newline.

Both commands use the same [integrated Linux server](../../../../batching/prefix-blocks/dense/combined/integrated/README.md), three CPU workers on Linux CPUs 0, 2 and 4, an identical batch pool, 4,096 context positions and a 256-token microbatch. Each must report the mapped AVX-512 VNNI Q4_K kernel, four-query pairing and prefetch.

- A uses `--weights mapped` with `LLMCPU_GROUPED_KV=0 LLMCPU_KV512=1 LLMCPU_KV512_PREFETCH=1`. This selects the earlier preset's decode operations manually.
- B uses `--tuned-ops` with automatic weight selection. In addition to the same mapped weights and decode operations, its trace must show wide prompt products, key transposition and uniform mask handling. The launcher must report the prompt and decode selections on standard error.

Each invocation starts a Python client and a fresh server. Linux can retain pages in the file cache. This measures one article question on one CPU. The [prompt score check](../README.md) separately tests full vocabulary scores.

## Clocks

The initial AB pair checks selection and output. Its times are excluded. Timing requires the exact check report and uses four pairs in AB, BA, BA, AB order.

* Launch to first stdout byte includes startup, setup, prompt processing and delivery of the first answer byte to the controller. Launch to exit includes the rest of generation and shutdown.
* Request to first output counts the first streamed content or reasoning event. Request to first visible event counts the first nonblank answer text. Both intervals begin after setup.
* Server prompt processing is the server's own `prompt_ms` for all 3,264 input tokens.

## Verify offline

From the checkout root, use Python 3.11 or newer and GNU patch. The [collector](collect.py) reconstructs the changed files, audits each original report and console log, and recomputes the paired statistics. Add `--complete` to require both the check and the four timed pairs. These commands require no model, server or CPU extensions.

```bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/four/command
python3 -BS "$d/test_chat.py" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
```

## Repeat on Linux

Start with the [integrated source export](../../../../batching/prefix-blocks/dense/combined/integrated/README.md#reconstruct-the-source) at `$joint`, a mapped model under `models` and the original Linux executable at `build/linux/bin/llama-server`. Another compiler or build can produce a different binary hash. This controller requires the recorded build. Use a separate directory for the launcher change.

```bash
set -euo pipefail
d="$PWD/results/desktop/avx512/prompt-attention/four/command"
python3 scripts/fetch_desktop.py qwen3-4b
out=$(mktemp -d)
s="$out/src"
mkdir "$s"
cp -a "$joint"/{src,scripts,tests,examples,Makefile,README.md,DESKTOP.md,llmcpu.ps1} "$s/"
for k in .deps results models; do ln -s "$PWD/$k" "$s/$k"; done
ln -s "$(realpath "$joint/build")" "$s/build"
gzip -dc "$d/release.patch.gz" | patch -d "$s" -p1 -F0 --batch --forward -s
python3 -BS "$d/collect.py" --parent "$joint" --source "$s"
server=$(python3 -BS -c 'import json,sys; print(json.load(open(sys.argv[1]))["server"])' "$d/captures.json")
cmd=(taskset -c 0,2,4 python3 -BuS "$d/chat.py")
flags=(--source "$s" --pins "$d/after.sha256" --server-sha "$server")
"${cmd[@]}" preflight "${flags[@]}"
"${cmd[@]}" check "${flags[@]}" --out "$out/q4chat104-check.json" >"$out/q4chat104-check.log" 2>&1
"${cmd[@]}" time "${flags[@]}" --proof "$out/q4chat104-check.json" \
    --out "$out/q4chat104-time.json" >"$out/q4chat104-time.log" 2>&1
```

The `audit` action accepts the same arguments for each phase, omitting `--source`. Compare its output with the corresponding console log. The collector's `--compare DIR` compares against the original stored bytes. Fresh runs have different clock readings.
