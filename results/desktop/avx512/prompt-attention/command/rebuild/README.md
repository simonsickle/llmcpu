# Reconstruct the integrated launcher

[Command comparison](../README.md) · [Source manifest](source.sha256) · [Last launcher change](release.patch.gz)

Run `python3 -BS results/desktop/avx512/prompt-attention/command/rebuild/verify.py` from the repository root. The verifier applies all three launcher changes in order. It joins the final launcher files to the recorded native source and compares both the source hashes and Linux server identity to the original command check. The offline check uses Python 3.11 or newer and GNU patch.

## Repeat the command

Follow the [native build](../../windows/README.md#build-and-run-on-linux) and [graph comparison](../../windows/graphs/graphs.md#repeat). The command uses the regular GCC operator with internal AVX-512 functions. Keep that source and all graph build inputs unchanged. In the same shell, make a separate export with the launcher files for the command check.

```bash
set -euo pipefail
p="$PWD/results/desktop/avx512/prompt-attention/command/rebuild"
q="$PWD/results/desktop/kv-wide/four"
source="$work/command"
mkdir "$source"
cp -a "$s"/{src,scripts,tests,examples,Makefile,DESKTOP.md,README.md,llmcpu.ps1} "$source/"
for change in "$q/preset" "$q/launcher" "$p"; do
    gzip -dc "$change/release.patch.gz" | patch -d "$source" -p1 -F0 --batch --forward -s
done
python3 scripts/fetch_desktop.py qwen3-0.6b
for k in .deps models results; do ln -s "$PWD/$k" "$source/$k"; done
mkdir -p "$source/build/linux/bin"
ln -s "$work/ops/normal/bin/llama-server" "$source/build/linux/bin/"
python3 -BS "$p/verify.py" --source "$source"
```

Use this export as `$source` in the [timing instructions](../README.md#repeat-on-the-original-linux-build). The build check requires the archived server hash. A different compiler or dependency revision may produce another executable and require a separate comparison.
