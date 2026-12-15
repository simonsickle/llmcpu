# Guarded GPT-OSS CPU prefix reuse

**The guard recovered exact scores after the 257-position rewind.** The [four-request replay](raw/ossblocks58-recovery.json) recomputed the second prompt from scratch. Its next two requests safely reused 768 IDs each after rewinds of 255 and 9 positions. The observed cache counts were 0, 0, 768 and 768. All 16 output IDs, text fragments and 3,217,408 FP32 scores per arm matched the earlier executable’s fresh controls.

The [score and timing records](summary.md) test a narrow way to skip repeated work on an existing server. Keep the ordinary sliding-window cache, reuse complete 256-token chunks only, and recompute when the earlier answer puts the shared boundary too far back. The first request always starts fresh. An unrelated request receives no prefix credit.

Two earlier tests motivated these limits. The [larger cache](../pilot/README.md) changed 12 of 12 full-vocabulary score hashes on a 768-ID prefix, even with reuse disabled. On the [ordinary ring](../ring/summary.md), a sequence of rewinds by 255 and 256 positions matched fresh prefill. Moving the first rewind to 257 changed all four scores on that request and all four on the following shorter rewind. All eight greedy IDs still matched. Checking only the answer text would have missed this failure.

## Rule and setup

Let `P` be the prior prompt length, `Q` the current length, and `N` the prior number of generated IDs. Only `N − 1` generated positions have entered the cache. Let `L` count common initial IDs between the prior stored sequence and the new input. The last complete candidate is the greatest multiple of 256 no larger than `min(L, P − 1, Q − 1)`. The two final prompt IDs are excluded so the last-layer output gather stays in the recomputed part of each prompt.

For a positive candidate `C`, the server checks that `P + N − 1 − C` is between 1 and 256 inclusive. It checks the actual occupied cell count, positions and sequence membership in both KV stores. The rule conservatively limits the rewind to half the sliding ring. A rejected cut starts again at physical position zero. The guard excludes incompatible models, layouts and server modes. See the [measured source hashes](source.json) and [compressed release patch](build-inputs/release.patch.gz).

The measured b13171 Linux CPU binary uses one 2,048-token slot, batch 2,048, microbatch 256, three prompt workers and three decode workers. The Linux affinity snapshots cover the same guest CPUs 0, 2 and 4. This AMD EPYC 9V74 VM ran the mapped [GPT-OSS 20B MXFP4 GGUF](../pilot/README.md#collection-and-source-identity) with AVX-512 VNNI MXFP4 and Q8_0 markers. The recorded FP16 stores are 2,048 cells for 12 ordinary layers and 512 cells for 12 sliding-window layers, totaling 60 MiB of KV tensor data. The attention window remains 128 tokens. No checkpoint, external RAM cache, context shift, unified KV, GPU layers, startup probe, draft or startup warmup is enabled.

| Arm | Prefix guard | Per-request prompt reuse |
| --- | --- | --- |
| Original | Disabled | Always off |
| Recompute | Enabled | Always off |
| Reuse | Enabled | On after the first request |

The [collector](study.py) uses the bundled server helper and pretokenized requests to the raw completion endpoint, with explicit seed 1 and greedy host sampling. It checks the live model path, executable, idle slot and affinity. For the two enabled arms, `LLMCPU_PREFIX_BLOCKS=1` and `LLMCPU_PREFIX_OSS=gpt-oss-20b` require the matching slot markers. The server starts with `--no-cache-prompt`. The request payload alone activates reuse for later questions. This is a resident HTTP test. It omits command-line startup and per-question tokenization from request timing.

## Workloads and checks

The [fixtures](cases.py) use the [public fictional staff directory](../../../../document-alignment/staff.csv). The summary lists the completed subset. Only published rows represent observations.

| Case | Coverage |
| --- | --- |
| quick, aligned | Three queries after exactly 256 or 768 shared IDs. The original arm must also match the first release's fresh scores. |
| edges | Nested, repeated and shortened prompts at 255, 256, 257 and 258 IDs. One continuation contains three prior generated IDs even though that prior prompt has no complete nonterminal block. |
| limits | After 768 shared IDs, try distances 255, 256, 257 and 1. Finish with an unrelated shorter request. |
| recovery | Repeat the first three inputs of the failed 257/255 test, then try a nine-ID rewind. The expected cache counts are 0, 0, 768 and 768. The [extra verifier](recovery.py) checks all 16 original rows against the prior release. |
| directory | Five complete raw prompts with 42 directory entries and unequal question lengths. Tokenize each full text normally. |
| chat | Three arithmetic questions with a shared directory and the model's ordinary chat template. |
| final | Optional diagnostic with a continued final-answer message. |

Fixed-length checks ignore EOS to exercise the specified number of output positions. The chat checks allow natural EOS and use a cap of 96. A chat pass requires at least one EOS stop. All raw output IDs, visible text, length or EOS stop, cache hits, score hashes and marker order are checked by the [offline validator](gate.py). It reconstructs cache boundaries using the actual prior ID count. Each score hash covers the entire 201,088-value FP32 array before sampling. The reports preserve hashes and omit the float arrays. A changed hash does not measure the size of the numerical change. After a changed ID, later rows may have different causal histories. No quality grade is inferred.

The optional [timing protocol](timing.py) accepts a passing directory or ordinary chat proof only. Four pairs start eight servers serially with recompute first, reuse first, reuse first and recompute first. Timing omits full score hashing and retains the delivery and prefix checks. Every request must match the prior proof on input, output, text, stop and expected cache count. Sequence time covers all requests including the first uncached prompt. Later first-token time sums request start to first returned ID for later requests. Later prompt and generation durations come from server counters. Setup plus sequence includes launcher setup but excludes tokenizer preparation and the initial GGUF identity check. Each launch can benefit from prior file-system cache state. These comparisons cannot establish ordinary single-token speed or cold-start behavior on independent machines.

## Verify

Run at the repository root with Python 3.11 or newer. No model is needed. The [archive validator](archive.py) checks file hashes and reconstructs every record, console transcript and result table. A verified archive may contain a rejected observation. In each JSON the verdict identifies the individual outcome.

~~~bash
study=results/desktop/batching/prefix-blocks/gpt-oss/integrated
python3 -BS "$study/archive.py"
python3 -BS "$study/test_integrated.py"
python3 -BS "$study/gate.py" "$study/raw/ossblocks58-quick.json"
~~~

Use `recovery.py check REPORT` for recovery and `timing.py check REPORT --proof SCORE_REPORT` for timings. For the original series, `archive.py --add` accepts new, complete `local-runs/mx18/ossblocks58-*.json` files with same-stem `.log` files. It refuses replacements, checks new observations and regenerates the table and checksums. Run the plain archive command again for a full independent pass. `--complete` additionally requires the seven primary scenarios and directory timings.

## Recreate the source and run

The [base revision](https://github.com/simonsickle/llmcpu/commit/522acd69fb19095d27988436a9ba377ac66cd4097f841fdd26bf48eebe56a384) and the exact patch reconstruct the tested source. The [binary receipt](build-inputs/binaries.sha256) pins one executable. Rebuilding at a different path or with another toolchain can produce a different executable digest. This collector rejects a different binary. For exact replay, set `server` to the original executable and `model` to the pinned file named `gpt-oss-20b-MXFP4.gguf`. The shell needs GNU Git, tar and Python. The exact server is a Linux x86-64 build with GNU 14.2.0 and llama.cpp b13171.

~~~bash
set -eu
study="$PWD/results/desktop/batching/prefix-blocks/gpt-oss/integrated"
work=$(mktemp -d)
python3 -BS "$study/archive.py" --manifest "$work/receipts"
mkdir "$work/repo"
git archive "$(cat "$work/receipts/base")" scripts src/desktop tests \
    results/desktop/document-alignment/staff.csv | tar -x -C "$work/repo"
(cd "$work/repo" && git apply "$work/receipts/release.patch")
python3 -BS "$study/archive.py" --source "$work/repo"
mkdir "$work/repo/models"
ln -s "$(realpath "$model")" "$work/repo/models/gpt-oss-20b-MXFP4.gguf"
export TMPDIR=/dev/shm OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
base=(--repo "$work/repo" --manifest "$work/receipts" --server "$server")
taskset -c 0,2,4 python3 -BuS "$study/study.py" "${base[@]}" \
    --scenario directory --out "$work/directory.json"
taskset -c 0,2,4 python3 -BuS "$study/recovery.py" "${base[@]}" \
    --scenario recovery --out "$work/recovery.json"
taskset -c 0,2,4 python3 -BuS "$study/timing.py" run "${base[@]}" \
    --proof "$work/directory.json" --out "$work/time-directory.json"
~~~

The original captures used the same entry points with defaults for the local source, server and receipt paths. Report names were `local-runs/mx18/ossblocks58-CASE.json`. The optional `--capture-only` score flag lets a serial queue keep a complete negative observation without stopping. It leaves the stored verdict unchanged. Each invocation verifies the entire model and executable and holds an advisory model lock. Select a new output path for each run.
