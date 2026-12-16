# Dense partial reuse near the boundaries

[Results](summary.md) · [Capture hashes](captures.json) · [Driver](edges.py) · [Parent build](../README.md)

The [directory study](../summary.md) tests repeated questions. This check isolates short inputs, exact repeats and requests that start with part of a previous answer. The two servers see the same eight prompt token arrays in the same order. One recomputes every prompt. The other can retain complete 256-token blocks and eligible groups of 32 additional prompt tokens. Each prompt must leave at least 64 tokens in its final chunk for any extra credit.

The fixtures start with prefixes of a tokenized directory prompt. The first generated token from each of two reference replies becomes part of a subsequent prompt. These inputs deliberately exercise the boundary between a prompt and its answer. Each request generates two tokens with EOS ignored.

| Prompt length | Expected reuse | Why |
| ---: | ---: | --- |
| 95 | 0 | First request |
| 96 | 0 | The preceding prompt is too short to keep 32 and leave 64 |
| 97 | 32 | Extend the 96-token prompt by its first generated ID |
| 127 | 0 | A changed ID limits the match to 31 |
| 128 | 32 | The preceding 127 tokens permit only one extra group |
| 128 | 64 | Exact repeat |
| 256 | 32 | A second changed ID limits the match to 63 |
| 257 | 0 | Extend the preceding prompt by its first generated ID across the block boundary |

Each arm receives 1,184 prompt tokens and samples 16 output IDs. The expected credit reduces prompt evaluation to 1,024 tokens. The score checks compare a digest of all 151,936 FP32 vocabulary values at every decision. The settings use the same mapped Q4_K_M file, one 2,048-position slot and three Linux workers. Each CPU setting has its own reference. The AVX2 run disables both VNNI and AVX-512.

The [collector](collect.py) checks the launch manifest against [the original driver and server](../launch.sha256), replays each comparison and verifies its transcript. It independently counts differences in score rows, sampled IDs and text. A difference in any of these rejects the optimization for that run. A valid rejection stays in the archive. A broken trace or incorrect cache count fails verification. This experiment measures parity and the number of prompt tokens evaluated. It gives no timing or answer-quality estimate.

## Check offline

Use Python 3.11 or later at the repository root. No model is required. Add `--complete` to require both models on both CPU settings. Add `--require-pass` to fail if any valid comparison rejected the optimization.

```sh
d=results/desktop/batching/prefix-blocks/dense/partial/edges
python3 -BS "$d/test_edges.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
```

## Repeat on Linux

Use the [parent setup](../README.md) including the source export `s`, its exact server and both GGUFs. Keep Linux CPUs 0, 2 and 4 available. The commands below bind the new run to that same parent manifest.

```bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/dense/partial/edges
w=$(mktemp -d)
python3 -BS "$d/edges.py" prepare --source "$s" --pins "$w/launch.sha256" --parent "$d/../launch.sha256"
cmp "$w/launch.sha256" "$d/launch.sha256"
for model in qwen2.5-1.5b qwen3-4b; do
    for setting in check avx2; do
        flags=()
        if [[ $setting == avx2 ]]; then flags+=(--avx2); fi
        file="$w/$model-$setting"
        taskset -c 0,2,4 python3 -BuS "$d/edges.py" check --source "$s" --pins "$w/launch.sha256" \
            --model "$model" "${flags[@]}" --out "$file.json" >"$file.log" 2>&1
        python3 -BS "$d/edges.py" audit --pins "$w/launch.sha256" --out "$file.json" | cmp - "$file.log"
    done
done
```
