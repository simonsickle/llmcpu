# GPT-OSS 20B with balanced launch order

**With early router reads already enabled, adding next-layer predictions finished sooner in 6 of 18 cold pairs.** The median paired ratio was 0.924×. Compared with ordinary layer reads, both changes together finished sooner in 10 of 18 pairs. Of 2,737 forecast windows, 2,637 were needed and 2,631 were fully resident in time.

[All timings and advice counts](findings.md) · [Individual comparisons](pairs.csv) · [Original experiment](../../read-ahead.md#do-the-forecasts-reduce-latency)

## What the comparison isolates

* **Layer** asks Linux to bring in the current layer’s actual expert weights.
* **Meta** also requests router, normalization and bias tensors early.
* **Issue** combines Meta with next-layer prediction and early reads for the predicted expert windows.

All three arms run the full model on its original mapped GGUF, using the same server executable with three CPU workers. None changes which experts the model chooses. Issue versus Meta tests the combined cost of scoring and sending advice. The earlier [four-way study](../../read-ahead.md#do-the-forecasts-reduce-latency) had a separate observation arm for scoring alone. Its Issue arm ran before Layer in three of the four rounds for each prompt. In this follow-up each arm runs twice in every position, and each pair occurs three times in each direction.

| Prompt | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| [The](tiny.json) | LMI | MIL | ILM | LIM | IML | MLI |
| [Short question](short.json) | MIL | ILM | LMI | MLI | LIM | IML |
| [Python function](code.json) | ILM | LMI | MIL | IML | MLI | LIM |

L, M and I denote the three arms in launch order. The prompts are the exact strings in the earlier [tiny](../oss-repeat-tiny.json), [short](../oss-repeat-short.json) and [code](../oss-repeat-code.json) reports. A new server handles two identical raw completions. Sampling uses temperature 0, seed 1 and eight fixed output IDs even if an end token arrives. The launcher disables both prompt caching and context checkpoints. Context is 2,048 tokens.

These measurements come from an AMD EPYC 9V74 Linux VM with 16 GiB of RAM, 4 KiB pages and CPUs 0, 2 and 4. The launcher required AVX-512 VNNI traces for Q8_0 and MXFP4, layer coverage across 24 layers and 72 projections per graph, and active prediction hints in the first Issue request. The server used CPU inference throughout. Independent jobs ran between prompt studies. The data capture no device-cache state. Evicting this one 11.28 GiB file from the guest page cache leaves the host and storage caches free to retain data.

## How to interpret the results

The first request’s elapsed time excludes setup and a separate prompt-length call. Launch includes both. The after-first interval is measured separately per request, by subtracting the arrival time of the first ID from completion time. Some setup times differed before prediction could run, so the full launch difference cannot be attributed to forecasts alone. The six rounds per prompt provide limited evidence about small effects. Neither process reads nor advised byte counts measure actual SSD traffic.

Each comparison divides control time by candidate time within the same round, then takes the median. Pooled medians use all prompt-round ratios with equal weight. Strict wins count ratios above 1×. A single launch contributes to two comparisons, so the 54 comparisons are correlated. The CSV records every order and every loss. The column `earlier` means the candidate ran earlier than the control. Counter changes subtract the control from the candidate.

Hash checks cover the input IDs at launch and both output streams. Selected expert payloads match for each graph, which does not establish identical expert IDs. The [16-position check](../router-decode.json) and [456-position check](../router-dropfull.json) used a separate score executable from the same development build. All five configurations matched the mapped references on 3,217,408 and 91,696,128 FP32 scores respectively. No new logits were collected by the timing harness.

## Verify without loading a model

Run from this directory with Python 3.11 or later. The [offline validator](validate.py) checks arm order, score-independent ID references, timing identities, CPU placement, cache state, predictor budgets, counts, per-graph payloads and all saved paired speedups. The [report generator](report.py) rebuilds the CSV, timing tables and checksums in memory. The journal digests come from reconstructing each original 20-line journal. The exporter compared the reconstructed bytes against the journal before publication. The [fixtures](fixtures.py) use saved rows and a mock server.

~~~sh
sha256sum -c SHA256SUMS
python3 -BS report.py
python3 -BS fixtures.py
~~~

With the surrounding published results available, run `python3 -BS report.py --references ..` to check the input and output digests, the earlier four-way comparisons and both independent score checks.

## Repeat on Linux

Start in this report directory. Set `SRC` to a separate clean checkout at revision `2172377`. The [source fingerprints](../tail38/reproduction/look37.sha256) identify the original reader and benchmark modules. No experimental patch is required. Use x86-64 Linux with AVX-512 VNNI, 4 KiB pages, Python 3.11 or newer, CMake 3.24 or newer and Ninja. The project pins llama.cpp b13171 at `88405c1afe4557e6e90e078650d94d61a3a568aa`. Build paths and toolchains can change executable digests.

~~~bash
set -eu
R=$PWD
cd "$SRC"
sha256sum -c "$R/../tail38/reproduction/look37.sha256"
bash scripts/build_desktop.sh
python3 scripts/fetch_desktop.py gpt-oss-20b
~~~

Keep that shell and working directory. Close all other readers of the GGUF before requesting eviction. The [runner](run.py) uses the original [benchmark’s](../../../../scripts/bench_gguf_reads.py) identity, ownership, link-count, size, SHA-256 and advisory locking checks. Each launch requires zero pages resident immediately beforehand. Choose three available CPUs and a fresh output directory. The benchmark records the actual affinity mask and server hash. It reuses the original stream-gguf mode, per-layer demand and optional metadata and prediction controls.

~~~bash
export OPENBLAS_NUM_THREADS=1 TMPDIR=/dev/shm
D=local-runs/gpt-oss-rotation
mkdir -p local-runs
mkdir "$D"
for prompt in tiny short code; do
    taskset -c 0,2,4 python3 -Bu "$R/run.py" --binary build/linux/bin/llama-server \
        --drop-gguf --prompt "$prompt" --out "$D/$prompt.json"
done
python3 -BS "$R/report.py" --replay "$D"
~~~

The local replay needs all three complete JSON reports and their matching `.json.rows` journals. An incomplete journal preserves the failure. Use fresh names for a restart. The local calculator checks for one server and one CPU placement across all three prompts. It writes only the new reports’ derived files, leaving the published evidence unchanged.
