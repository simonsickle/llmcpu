# Production checks for one-slot CPU prefix reuse

On eight questions about one document, reuse cut median request-sequence time from 38.23 to 9.56 seconds on Qwen3 0.6B and from 25.38 to 8.74 seconds on Granite. The [median paired speedups](summary.md) were 3.892× and 2.913×. Each model won all four pairs. Time waiting for the first token across the seven later requests improved 9.365× and 5.245× respectively. Generation after the first token won only two of four pairs per model. See [CLI checks](commands/README.md), [separate rebuild checks](rebuild/README.md) and the [usage guide](../../../../../DESKTOP.md#shared-documents).

Across the directory, boundary and restricted-ISA tests, complete blocks reproduced 340 generated IDs and the digests of all 34,185,470 FP32 scores. On the directory prompts, allowing arbitrary cache cuts changed 56 score rows per model. Granite also changed 22 of 64 output IDs and five of eight texts. The extra recomputation preserves the original prompt chunk boundaries.

This study tests the production server's 256-token prompt cache on Qwen3 0.6B Q8_0 and Granite 3.0 1B A400M Q4_K_M. Each model has independent proofs, controls and timings. The [earlier pilot](../README.md) used another executable. Its reports cannot serve as evidence for this build.

The generated [results](summary.md) and [machine-readable comparisons](summary.json) include only verified records. The [manifest](manifest.json) binds each original JSON, its compressed copy, the console transcript and the command. The [build inputs](sources.json) identify the tested tree, runtime, scripts, model revisions and launcher fingerprints.

## Workload and interpretation

The [launcher](../run.py) sends sequential, pretokenized HTTP requests to a fresh server per policy. Each server uses one 2,048-token slot, a 2,048-token batch, 256-token microbatches and three workers for prompt processing and generation, pinned to guest CPUs 0, 2 and 4 on an AMD EPYC 9V74 Linux VM. Weights remain mapped without repacking or startup warmup. GPU layers, context shifting, rollback checkpoints, external cache storage and speculative generation are disabled. Each request uses greedy host sampling with seed 1 and ignores EOS to enforce equal work. These are raw completion comparisons. They do not measure CLI launch time or grade answers for factual accuracy.

| Policy | Retained state when starting the next request |
|---|---|
| Fresh | Recompute the whole prompt |
| Blocks | Keep complete 256-token chunks shared with the previous prompt, stopping before both final prompt tokens |
| Automatic | Use the server's ordinary longest cached prefix, including earlier generated tokens if they match |

The first request always starts uncached. Blocks reserves the last chunk containing a final prompt token for recomputation so the attention and final output selection have the same input shape as fresh prefill. A final token sampled from an answer is delivered without being decoded into the KV cache. The checker accounts for this when reconstructing Automatic decisions.

| Record | Inputs per launch | Output IDs per input | CPU setting | Purpose |
|---|---:|---:|---|---|
| directory | 8 | 8 | AVX-512 VNNI available | All three policies on questions about the [staff list](../../../document-alignment/staff.csv) |
| edges | 14 | 3 | AVX-512 VNNI available | Nested prompts around complete chunks, a repeated 769-token prompt and shorter replacements |
| avx2 | 8 | 8 | VNNI and AVX-512 disabled | Full directory comparison against that setting's own fresh reference |
| time | 8 | 8 | AVX-512 VNNI available | Four paired launches per policy using the model's unrestricted directory proof |

For each output step the score launches hash a full FP32 vocabulary vector before sampling. The launcher checks internal slot, position, prompt flag, vocabulary width and delivered ID in order. Blocks must match Fresh on every prompt ID, output ID, text digest and score digest. Automatic differences are retained. After the first differing generated ID, subsequent rows may involve different histories. A digest mismatch does not quantify the numerical difference. Comparisons remain within each ISA setting.

Timing runs omit score hashing and Automatic. A timing report must reference the exact original directory JSON by SHA-256 and repeat its inputs, output IDs and text hashes. Both launch orders occur twice in the sequence Fresh first, Blocks first, Blocks first, Fresh first. Sequence wall time spans all eight HTTP requests after prompt preparation, including the first uncached request. Later phases sum the seven subsequent requests for each launch. First-token timing runs from request start to the first streamed token. Server generation covers work following the first ID. Setup includes server initialization and stays outside the measured sequence. Clock fields in score reports never enter the timing comparison.

The reported ratio is the median of paired Fresh seconds divided by Blocks seconds. A value above one favors reuse. Fresh time, Blocks time and seconds saved are separate medians. The four-launch column pairs opposite launch orders and divides the sum of the two Fresh times by the sum of the two Blocks times. A win requires strictly lower elapsed time. Ratios for shared documents cannot predict speed for unrelated prompts or single-token generation.

## Check the archive offline

Run from the repository root with Python 3.11 or later. The verifier uses the standard library, the fingerprinted [independent validator](../audit.py) and [timing calculations](../report.py). It decodes the original JSON bytes, checks each control and cache boundary, rejects missing or reordered arms, rebuilds the console transcript and recomputes the published summaries. The score records retain hashes and token IDs. Raw floating-point arrays and the streaming server trace are unavailable offline. A new replay is needed to check the execution itself.

~~~bash
study="$PWD/results/desktop/batching/prefix-blocks"
check="$study/release/verify.py"
python3 -BS "$study/test_reuse.py"
python3 -BS "$study/release/test_release.py"
python3 -BS "$check"
~~~

Use `--complete` to require all eight records. The default checks the published subset while a series is in progress. Use `--extract` with a new directory to restore original JSON and console bytes, preserving any byte-level proof links.

~~~bash
work=$(mktemp -d)
python3 -BS "$check" --extract "$work/verified"
~~~

## Reproduce on the tested source

Use a checkout containing this production release. The commands below export the measured base and take just the six release edits from the selected checkout. Both stages verify file hashes. If the checkout has since changed, set `release` to a revision containing the six tested file versions. Use GNU 14.2.0, CMake 3.24 or later, Ninja, Git, Python 3.11 or later and Linux x86-64 with AVX-512 VNNI. The original unrestricted launchers require CPUs 0, 2 and 4. Run one model benchmark at a time.

~~~bash
set -euo pipefail
study="$PWD/results/desktop/batching/prefix-blocks"
check="$study/release/verify.py"
work=$(mktemp -d)
source="$work/source"
mkdir "$source"
base=567c6bc0affd2f3d119ff825d5f53a2afa337cdfc2daf71ee19b6ce4a003b54a
release=$(git log -1 --format=%H --diff-filter=A -- src/desktop/prefix_blocks.cmake)
test -n "$release"
git archive "$base" scripts src/desktop tests | tar -x -C "$source"
python3 -BS "$check" --base "$source"
git archive "$release" scripts/batch_prompts.py scripts/local.py src/desktop/CMakeLists.txt \
    src/desktop/prefix_blocks.cmake src/desktop/prefix_blocks.hpp tests/test_prefix_blocks.py \
    | tar -x -C "$source"
python3 -BS "$check" --source "$source"
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git "$source/.deps/llama.cpp"
cmake -S "$source/src/desktop" -B "$source/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF
cmake --build "$source/build/linux" --target llama-server --parallel 3
binary="$source/build/linux/bin/llama-server"
~~~

Place the pinned GGUFs in the export's `models` directory or run the exported [model fetcher](../../../../../scripts/fetch_desktop.py) once for each alias. The two files total about 1.46 GB. The launcher checks their hashes. A rebuilt server may have a different executable digest. All runs in a new series must use that same build.

~~~bash
export OPENBLAS_NUM_THREADS=1
out="$work/replay"
mkdir "$out"
python3 -BS "$check" --commands > "$work/commands.sh"
source "$work/commands.sh"
python3 -BS "$check" --fresh "$out"/*.json --server-sha "$(sha256sum "$binary" | cut -d' ' -f1)" --complete
~~~

A fresh replay leaves the published records unchanged. For additional original-server captures, retain each JSON with the adjacent same-stem `.log` and give their JSON paths to `verify.py --add`. The verifier checks the existing archive first and refuses changed replacements. The matching directory proof must precede a timing record or be supplied in the same import.
