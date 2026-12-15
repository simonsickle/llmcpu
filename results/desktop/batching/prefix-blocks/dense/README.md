# Reusing document prefixes on Qwen2.5 1.5B and Qwen3 4B

[Verified records](summary.md) · [Per-request comparisons](summary.json) · [Original capture hashes](manifest.json) · [Source and executable identities](sources.json)

This experiment extends [one-slot block reuse](../release/README.md) to two mapped Q4_K_M models. Each prompt starts with a [fictional directory](../../../document-alignment/staff.csv) and ends with a different question. The server can keep only complete 256-token blocks common to the current and preceding prompt. It excludes each prompt's final token and all generated answers. The same boundary rule applies to both models.

## What the measurements cover

The server runs on an AMD EPYC 9V74 Linux VM with three CPU workers on guest CPUs 0, 2 and 4, a 2,048-token context and a 256-token microbatch. The command client and the server experiments use different clocks and stopping rules.

| Record | Work and comparison |
| --- | --- |
| directory | Eight raw questions, eight forced output tokens each. Fresh prefill, complete blocks and the ordinary automatic cache run separately. |
| edges | Fourteen nested prompts of 255 to 771 tokens, three output tokens each, including a repeated 769-token input. |
| avx2 | Same directory check with AVX-512 and VNNI disabled. Each restriction has its own fresh reference. |
| time | Four pairs of fresh versus complete blocks with the exact input and outputs of the unrestricted directory proof. The timer includes eight HTTP requests and excludes setup and tokenization. |
| CLI smoke | Two untimed chat commands with two directory prompts, an unrelated short prompt and a repeat of the first question. |
| CLI raw and chat | Four pairs of complete command launches per input style. These allow natural stopping up to eight generated tokens and include initialization, tokenization, generation and shutdown. |

[Server scores](run.py) cover every output step and all 151,936 FP32 vocabulary entries. Before writing a record the launcher checks the ordered server view, output position, score digest and delivered ID. The offline checks use the retained digests, token IDs, kernel markers and cache decisions. They cannot reconstruct the original float arrays. A different score digest says nothing about the size of the difference. In the automatic control, rows after a different output ID can have different histories.

The [command comparison](cli/run.py) requires identical stdout bytes in input order across every launch for a case. Its raw mode requires the corresponding directory score proof to verify tokenized prompt lengths. Each command includes its own server with one mapped slot. These commands measure natural responses and do not capture logit rows. Both timing studies run the recompute control first in pairs one and four and second in pairs two and three. Paired ratios divide recompute time by reuse time. Values above one favor reuse.

## Which configuration can use the path?

The dense selector requires the named model, one mapped file of the expected size, flash attention with F16 KV, no GPU layers, one 2,048-token slot with 256-token microbatches, and equal prompt and generation worker counts. It checks the output projection and all seven matrices in every layer for layout, shape, type and mapping bounds. The actual worker limits come from keeping at least four rows of the narrowest projection per worker. The launchers separately verify the model SHA-256. The native eligibility guard does not hash the model file.

| Model | Pinned GGUF | Layers | Worker limit |
| --- | --- | ---: | ---: |
| Qwen2.5 1.5B Instruct | [Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 28 | 64 |
| Qwen3 4B Instruct 2507 | [Q4_K_M](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/tree/a06e946bb6b655725eafa393f4a9745d460374c9) | 36 | 256 |

The isolated build uses `LLMCPU_PREFIX_DENSE` and confirms the alias and block size through the server slot response. Its selector stays independent of the ordinary parallel queue. The [model-free guard harness](fixture.cpp) exercised [230 synthetic conditions](guard.log). That check targets admission logic only. Each measured case must still pass its own live comparison. These records cover the isolated sources in this study. Later combinations with other CLI options require separate verification.

## Offline checks

Run on Python 3.11+ from the repository root. No model, build, or server is needed for this step.

~~~sh
d=results/desktop/batching/prefix-blocks/dense
python3 -BS "$d/archive.py"
python3 -BS "$d/test_archive.py"
~~~

Add `--complete` to require all 14 reports. Use `--extract NEW_DIRECTORY` for the original JSON and console bytes. Only records from the measured executable belong in the archive. For incremental import pass `--add` followed by original JSON files and retain their same-stem logs. Provide the directory proof in the same import or the existing archive for timed server and raw command comparisons. Existing pairs cannot be replaced.

## Repeat on Linux x86-64

The CPU server came from llmcpu revision `567c6bc` with the [original combined patch](combined.patch.gz). The [recorded Git diff](staged.patch.gz) represents the same changes. The [six-file incremental patch](candidate.patch.gz) starts from the earlier one-slot source tree recorded in [delta.json](delta.json). Apply only one route. The base revision predates the directory generator, so the example also copies the exact [fixture script](scenarios.py).

Use GCC 14.2, the [desktop build prerequisites](../../../../../DESKTOP.md#linux-x86-64), AVX-512 VNNI and access to CPUs 0, 2 and 4. Keep the launcher inside this checkout. Use a fresh export and output directory.

~~~bash
set -euo pipefail
study="$PWD/results/desktop/batching/prefix-blocks/dense"
base=567c6bc0affd2f3d119ff825d5f53a2afa337cdfc2daf71ee19b6ce4a003b54a
work=$(mktemp -d)
source="$work/source"
out="$work/records"
mkdir "$source" "$out"
git archive "$base" scripts src/desktop tests results/desktop/document-alignment/staff.csv \
    | tar -x -C "$source"
(
    cd "$source"
    gzip -dc "$study/combined.patch.gz" | git apply -
    mkdir -p results/desktop/batching/prefix-blocks
    cp "$study/scenarios.py" results/desktop/batching/prefix-blocks/
    python3 -BS "$study/archive.py" --source .
    c++ -std=c++17 -O2 -Wall -Wextra -Werror -Isrc/desktop -I"$study/fixture" \
        "$study/fixture.cpp" -o "$work/guard"
    "$work/guard"
    JOBS=3 bash scripts/build_desktop.sh
    python3 scripts/fetch_desktop.py qwen2.5-1.5b
    python3 scripts/fetch_desktop.py qwen3-4b
)
binary="$source/build/linux/bin/llama-server"
sha=$(sha256sum "$binary" | cut -d' ' -f1)
export OPENBLAS_NUM_THREADS=1
cpu=(taskset -c 0,2,4 python3 -BuS)
capture() {
    local name=$1
    shift
    "$@" --out "$out/$name.json" > "$out/$name.log" 2>&1
}
for model in qwen2.5-1.5b qwen3-4b
do
    run=("${cpu[@]}" "$study/run.py" "$model" --repo "$source" --binary "$binary" --weights mapped)
    cli=("${cpu[@]}" "$study/cli/run.py" "$model" --repo "$source" --server-sha "$sha")
    proof="$out/dense53-directory_$model.json"
    capture "dense53-directory_$model" "${run[@]}" --steps 8 --scores
    capture "dense53-edges_$model" "${run[@]}" --scenario edges --steps 3 --scores
    capture "dense53-avx2_$model" "${run[@]}" --avx2 --steps 8 --scores
    capture "dense53-time_$model" "${run[@]}" --steps 8 --proof "$proof" --rounds 4
    capture "dense53cli-smoke_$model" "${cli[@]}" --smoke
    capture "dense53cli-raw_$model" "${cli[@]}" --raw --proof "$proof"
    capture "dense53cli-chat_$model" "${cli[@]}"
done
python3 -BS "$study/archive.py" --fresh "$out"/*.json --server-sha "$sha" --complete
~~~
