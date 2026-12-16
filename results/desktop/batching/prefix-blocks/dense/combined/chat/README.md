# Shared directory questions through the chat client

[Answers and credits](summary.md) · [Capture hashes](captures.json) · [Script and server identities](launch.sha256) · [Vocabulary comparisons](../serve/summary.md)

Each model receives the same four JSON Lines in two independent [batch client](../../../../../../../scripts/batch_prompts.py) processes. One process uses `--recompute-prefix` and one uses `--reuse-prefix`. Both run on Linux CPU IDs 0, 2 and 4 with three workers, one mapped slot, a 2,048-token context and 256-token microbatches. Chat formatting, greedy sampling, natural end-of-sequence handling and a 16-token limit apply to every question.

The [questions](check.py) use the [staff directory](../../../../../document-alignment/staff.csv) with two branches. The first two look up Amina and Clara in the East branch. A short arithmetic question interrupts the shared context. The fourth question repeats the first. Its answer must match its earlier output without credit from either prior lookup. The report grades factual answers separately from the exact comparison between modes.

## Observations and checks

The [observer](observe.py) executes the normal CLI entry point in a new Python process and uses CPython profile events to observe the slot check and JSON exchanges. It copies the UTF-8 request and response bodies for the template, tokenization and completion calls. It records no HTTP headers. The client code, sampling settings and server requests are unchanged. Profiling costs time, and the two commands have different file-cache histories. This experiment makes no speed comparison.

The [audit](check.py) checks model and server hashes, deployment hashes, process affinity, command arguments, native slot identity, input text, template output, prompt IDs, completion settings, stop reason and token accounting. It derives credit independently from the number of equal leading prompt IDs. It caps the count below both prompt lengths, rounds down to a multiple of 256 and allows reuse from the immediately preceding prompt only. The second request must earn at least two blocks. All others must earn zero. The CLI also checks its own credit estimate against the server.

Input IDs and all reported output IDs must match between modes. The ordinary chat client does not request generation IDs. The comparison checks complete answer bytes, counts and stop reasons even when the server omits generation IDs. Both complete JSON Lines outputs must match byte for byte. The [separate score check](../serve/README.md) uses fixed output lengths and compares full-vocabulary hashes.

## Verify offline

Use Python 3.11 or newer from the checkout root. Add `--complete` to require both model reports. These checks need no model files or compiled server.

```bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/dense/combined/chat
python3 -BS "$d/test_check.py" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
```

## Repeat locally

Set `s` to the source export with the dense prefix changes, launcher and server built together. The deployed files are listed in [launch.sha256](launch.sha256). Place the Linux server in `build/linux/bin` and the corresponding GGUFs under `models` in that export. Run on a host with the specified CPU IDs available. A different binary or script revision requires a separate manifest. Choose a new output directory for every run.

```bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/dense/combined/chat
out=$(mktemp -d)
h=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
opts=(--pins "$out/launch.sha256" --server-sha "$h")
python3 -BS "$d/check.py" prepare --source "$s" "${opts[@]}"
for model in qwen2.5-1.5b qwen3-4b; do
    stem=chat103-q2-check
    if [[ $model == qwen3-4b ]]; then stem=chat103-q4-check; fi
    args=("$model" "${opts[@]}" --out "$out/$stem.json")
    taskset -c 0,2,4 python3 -BuS "$d/check.py" run "${args[@]}" --source "$s" >"$out/$stem.log" 2>&1
    python3 -BS "$d/check.py" audit "${args[@]}" >"$out/$stem.audit"
    cmp "$out/$stem.audit" "$out/$stem.log"
done
```

The [collector](collect.py) preserves the original report and console log and verifies their uncompressed bytes with `--compare DIR`. Replaying a fresh run produces its own capture, including server timing fields.
