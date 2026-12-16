# Sharing the GPT-OSS 20B expert reads

[Results](summary.md) · [Programs and sources](launch.sha256) · [Capture hashes and statistics](captures.json)

[STBLarge §4.2](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf) suggests prioritizing work the model already needs. Here three Linux CPU workers share page checks and read requests for the experts that the current layer has selected. This experiment uses the original 11.28 GiB MXFP4 GGUF. Both settings use [current-layer reads](../../../read-ahead.md#reading-gpt-oss-without-a-pack) with prediction and metadata priority off.

- A sets `LLMCPU_RAW_TEAM=0`. Worker zero handles all submissions.
- B sets `LLMCPU_RAW_TEAM=1`. On eligible layers two other workers can take windows of up to 2 MiB each. A window may already be resident, so checking it need not cause a read.

The [controller](team.py) runs one process at a time on CPUs 0, 2 and 4 with three workers. Both arms use the same executable for a given case. The [protocol](team_protocol.py) checks the input and output digests, every graph's selected weight volume and the AVX-512 VNNI Q8_0 and MXFP4 traces against [earlier GPT-OSS captures](../../down/live/summary.md). It requires all 24 layers and 72 projections per graph with zero fallback.

The smoke pair checks the code prompt. Two separate checker pairs compare all vocabulary scores at 456 positions and 16 singleton steps. The timed series uses four pairs per prompt in AB, BA, BA, AB order. Each server answers twice with prompt caching disabled, a 2,048-token context and eight fixed output tokens per response. The tiny prompt and singleton checks should never share submissions. The repeated request can use model pages left by the first. The host and storage caches can also stay warm. Process read counters include other server files and cannot measure physical disk traffic.

## Verify offline

From the repository root with Python 3.11 or later, check the stored reports and console logs, then reproduce the paired statistics. Add `--complete` to require all six cases.

~~~bash
set -euo pipefail
d=results/desktop/read-ahead/team/serve
python3 -BS "$d/test_team.py"
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat on Linux

Use a separate export of the experimental source with its CPU server and score checker in `build/linux/bin`, the launcher scripts, the score checker source and the original GGUF under `models/gpt-oss-20b`. Set `s` to that export's absolute path. Use a machine with AVX-512 VNNI, 4 KiB pages and the listed CPUs. Close other readers of the GGUF. Before each launch `--drop-gguf` requests eviction of just this file's pages and the controller requires zero resident pages. The lock is advisory.

~~~bash
set -euo pipefail
d=results/desktop/read-ahead/team/serve
out=$(mktemp -d)
pins="$out/launch.sha256"
bin="$s/build/linux/bin"
python3 -BS "$d/team.py" prepare --source "$s" --pins "$pins" \
    --server-sha "$(sha256sum "$bin/llama-server" | cut -c1-64)" \
    --checker-sha "$(sha256sum "$bin/check-desktop-logits" | cut -c1-64)"
for case in smoke full decode code short tiny
do
    name="$out/team106-$case"
    taskset -c 0,2,4 python3 -BuS "$d/team.py" run --source "$s" --pins "$pins" \
        --case "$case" --out "$name.json" --drop-gguf >"$name.log" 2>&1
    python3 -BS "$d/team.py" audit --pins "$pins" --out "$name.json" | cmp - "$name.log"
done
~~~

Keep all six cases in the same new directory. Each timing depends on the exact bytes of all three initial checks. A rebuilt executable can have a different hash.
