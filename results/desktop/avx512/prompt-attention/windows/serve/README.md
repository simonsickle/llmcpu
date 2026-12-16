# Microsoft x64 prompt attention in a Linux Qwen3 server

[Results](summary.md) · [Capture identities](captures.json) · [Source change](../README.md) · [Linux server links](../graphs/graphs.md)

The [driver](windows.py) sends the same uncached Qwen3 0.6B Q8_0 requests to two Linux processes per build. A uses ordinary attention. B requests AVX-512 products, key transposition and uniform-mask handling. The processes use mapped weights and three CPU workers on cores 0, 2 and 4.

| Build | Prompt implementation in B | Expected first-use markers in A / B |
| --- | --- | --- |
| `normal` | Generated GCC operator with internal AVX-512 functions | 0 / 3 |
| `external` | GCC caller with the four [Windows code entries](../probe/README.md) using the Microsoft x64 calling convention | 0 / 3 |
| `restricted` | Operator compiled without the wide functions, both servers also disabling VNNI and AVX-512 at run time | 0 / 0 |

Each path processes 512, 2,048 and 4,096 input IDs and returns four IDs per request. Each step records a SHA-256 digest of 151,936 FP32 vocabulary scores. That gives 1,823,232 values per path. These are checks of correctness and dispatch on Linux. Windows loading, native MSVC caller behavior and performance still need a Windows run.

The [collector](collect.py) verifies the source and server identities from the direct and graph archives. It replays the [row-bound collector](../../mask/rows/serve/README.md), including both automatic and AVX2 controls. It requires exact agreement on all score digests and their positions, tokenized inputs, generated IDs, text, stopping condition, prompt work and cache counters. It verifies each console log against the original JSON. The raw files retain their original bytes including timestamps. No wall-clock comparisons are drawn from these requests.

## Verify offline

Use Python 3.11 or newer and GNU patch from the repository root. Add `--complete` to the final Python command to require all three server builds.

```bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/windows/serve
python3 -BS "$d/test_windows.py" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
```

## Repeat on Linux

Follow the [native commands](../README.md#build-and-run-on-linux) and [graph commands](../graphs/graphs.md#repeat). Keep `s` set to the candidate source tree and `work` to the build directory. Run each check separately with all three indicated CPU IDs available. The driver requires the published server hashes, so another compiler version, dependency revision or build configuration can require a separate comparison.

```bash
set -euo pipefail
d="$PWD/results/desktop/avx512/prompt-attention/windows/serve"
python3 scripts/fetch_desktop.py qwen3-0.6b
if [[ ! -e "$s/models" ]]; then ln -s "$PWD/models" "$s/models"; fi
python3 -BS "$d/test_windows.py" --source "$s" -v
out=$(mktemp -d)
for kind in normal external restricted; do
    stem="win100-$kind-check"
    taskset -c 0,2,4 python3 -BuS "$d/windows.py" check --variant "$kind" --repo "$s" \
        --binary "$work/ops/$kind/bin/llama-server" --out "$out/$stem.json" >"$out/$stem.log" 2>&1
    python3 -BS "$d/windows.py" audit --variant "$kind" --out "$out/$stem.json" | cmp - "$out/$stem.log"
done
```

To keep independent evidence, copy the four Python files and this README into a fresh directory under the repository. Set `archive` to that directory. The collector reads the published native and row-bound archives from the repository. It refuses to replace a previous capture with different bytes.

```bash
archive=$(mktemp -d "$PWD/local-runs/captures.XXXXXXXX")
cp "$d"/{windows.py,test_windows.py,collect.py,test_collect.py,README.md} "$archive/"
for kind in normal external restricted; do
    python3 -BS "$archive/collect.py" --add "$out/win100-$kind-check.json" --compare "$out"
done
python3 -BS "$archive/collect.py" --complete --compare "$out"
```
