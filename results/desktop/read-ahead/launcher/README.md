# GPT-OSS 20B expert reads through the Linux launcher

[Results](summary.md) · [Source and binary identities](launch.sha256) · [Earlier cold and warm comparisons](../../read-ahead.md#reading-gpt-oss-without-a-pack)

The Linux preset requests reads for the experts the model actually selects. It asks for the gate, up and down projections together, using the original mapped MXFP4 file. This draws on the request priority idea in [STBLarge §4.2](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf). The [early router and speculative next-layer study](../rotation/README.md) covers separate options. The preset leaves both off.

The [check](check.py) starts two independent processes using the bundled CPU runtime. Both use 1,024 context positions, a 256-token microbatch and Linux CPUs 0, 2 and 4 for both worker pools.

* The manual command sets `LLMCPU_RAW_DEMAND=1` and passes `--weights stream-gguf`.
* The other command adds `--tuned-ops` to an ordinary launch, leaving weight selection at `auto`. The preset must report actual routing on standard error.

Each command uses `--bench 1` with the same raw input. This produces a four-token warm-up and a 16-token greedy continuation, both with EOS ignored and prompt caching disabled. The audit compares the prompt IDs, all 16 generated IDs and the text from the measured request. The diagnostic output must show the AVX-512 VNNI Q8_0 and MXFP4 row kernels, GGUF expert streaming and all 24 layers issuing three projection requests per graph. Every request uses the confirmed current-layer route with zero fallbacks. Hints can cover fewer bytes than the selected weights when the file is already cached.

The controller hashes the 12,109,566,624-byte model before either command. It holds a shared file lock, checks the file identity and metadata, and verifies the scripts and executable around the launches. The two commands therefore see different page-cache histories. This comparison only verifies selection and generated output. For latency data use the separate cold and warm measurements.

## Verify offline

Start at the project root with Python 3.11 or newer. No server, model or CPU extensions are needed.

```bash
set -euo pipefail
d=results/desktop/read-ahead/launcher
python3 -BS "$d/test_check.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
```

## Repeat on Linux

Use the [Linux build](../../../../DESKTOP.md#linux-x86-64) on a host with AVX-512 VNNI. Supply a source tree containing the launcher changes and its corresponding `build/linux/bin/llama-server`. Only one model with the expected filename may be available to the launcher's model search. The checked run uses no external server. To check a rebuilt binary create an independent manifest and output directory as shown below. An independently rebuilt executable can have a different hash.

```bash
set -euo pipefail
s="$PWD"
d=results/desktop/read-ahead/launcher
python3 scripts/fetch_desktop.py gpt-oss-20b
work=$(mktemp -d)
h=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
flags=(--server-sha "$h" --pins "$work/launch.sha256")
python3 -BS "$d/check.py" prepare --source "$s" "${flags[@]}"
out="$work/oss101-check.json"
taskset -c 0,2,4 python3 -BuS "$d/check.py" run --source "$s" "${flags[@]}" --out "$out" \
    >"$work/oss101-check.log" 2>&1
python3 -BS "$d/check.py" audit "${flags[@]}" --out "$out" >"$work/audit"
cmp "$work/oss101-check.log" "$work/audit"
```

The [collector](collect.py) supports `--compare DIR` for comparing the archive with the original JSON and adjacent console transcript. Fresh launches record their own timings.
