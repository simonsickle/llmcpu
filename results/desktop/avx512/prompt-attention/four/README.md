# Qwen3 4B prefill with packed keys and uniform masks

[Checked outputs](summary.md) · [Original capture identities](captures.json) · [Linux executable](../windows/graphs/graphs.md) · [Previous 4B scores](../../../kv-wide/four/serve/README.md)

The [driver](four.py) compares two Linux servers running Qwen3 4B Instruct 2507 Q4_K_M. Both map the original GGUF and use three workers on CPUs 0, 2 and 4. The model has 32 query heads and eight key/value heads. Each server has one slot, a 4,096-position context, a 256-token microbatch and FP16 keys and values.

- A processes its prompts with ordinary attention.
- B requests AVX-512 matrix products, key transposition and uniform mask handling with `LLMCPU_FA512=1`, `LLMCPU_FA512_PACK=1` and `LLMCPU_FA512_MASK=1`.
- The AVX2 control sets `LLMCPU_AVX512=0 LLMCPU_VNNI=0` in both processes. This checks software fallback in the same GCC executable.

The test uses prefixes of the [staff directory](../../../document-alignment/staff.csv) at 512, 2,048 and 3,584 input IDs. Each request evaluates the entire prefix, ignores EOS and returns four greedy IDs. The three requests process 6,144 input IDs per path. All 12 pre-sampling rows of 151,936 FP32 vocabulary scores are compared by SHA-256, covering **1,823,232 values per path**.

At 2,048 and 3,584 input IDs the first four winning IDs and score digests must also match the aligned prompts of the [earlier 4B experiment](../../../kv-wide/four/serve/summary.md) at the corresponding CPU setting. The earlier 3,584-token request reused 2,048 cached tokens. Here the entire 3,584-token prompt is processed again. No paired decode kernel is requested.

The [collector](collect.py) checks the original build receipts and launcher controls, replays both paths and regenerates every console line. With both captures present it also compares input IDs, model work, vocabulary digests, output IDs, text and stop conditions across CPU settings. The archive retains the exact JSON and log bytes. This test measures correctness and dispatch only.

## Verify offline

Run from the project root with Python 3.11 or newer and GNU patch. Add `--complete` to the final Python command to require the AVX2 capture. These checks need no executable or model file.

```bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/four
python3 -BS "$d/test_four.py" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
```

## Repeat on Linux

Start from the [source preparation](../windows/README.md#build-and-run-on-linux) and [server links](../windows/graphs/graphs.md#repeat). Use the regular GCC executable. The driver checks its archived hash, so a different build environment may require a separate comparison. Keep `$s` set to the matching source export and `$work` to the original build directory.

```bash
set -euo pipefail
d="$PWD/results/desktop/avx512/prompt-attention/four"
python3 scripts/fetch_desktop.py qwen3-4b
if [[ ! -e "$s/models" ]]; then ln -s "$PWD/models" "$s/models"; fi
python3 -BS "$d/test_four.py" --source "$s" -v
out=$(mktemp -d)
for arm in auto avx2; do
    stem=four104-mapped-check
    extra=()
    if [[ $arm == avx2 ]]; then
        stem=four104-mapped-avx2-check
        extra=(--avx2)
    fi
    taskset -c 0,2,4 python3 -BuS "$d/four.py" check --repo "$s" \
        --binary "$work/ops/normal/bin/llama-server" "${extra[@]}" --out "$out/$stem.json" \
        >"$out/$stem.log" 2>&1
    python3 -BS "$d/four.py" audit "${extra[@]}" --out "$out/$stem.json" | cmp - "$out/$stem.log"
done
```

A fresh comparison has its own clocks. The collector's `--compare DIR` option requires the original files, including those timestamps.
