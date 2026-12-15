# GPT-OSS 20B token generation on three CPU workers

**Keep the default scheduler.** A shared queue with 480 rows per work item won five of eight paired passes. The median ratio of 1.0302× fell below the variation between pairs. The candidate-first median was 0.9645×, and the candidate had a higher mean and 95th percentile across all measured calls. All tested score vectors matched. See the [paired measurements](measurements.md).

## What changed

The test compares two ways of assigning output rows to three CPU workers on a mapped GPT-OSS 20B. One ordinary decode step visits 24 layers, three MXFP4 projections per layer, and four selected experts per projection. Each selected projection has 2,880 rows. The model reads about 1.269 GB of logical expert weights per decode step. The [earlier operator profile](../../avx512/profiles/gpt-oss-20b-mapped.json) attributed 49.4% of its measured decode intervals to those products.

* The default gives each selected expert a dynamic queue of 45 claims, 64 rows each.
* The candidate uses the existing shared queue across experts. Each selected expert needs six claims of 480 rows each. A claim never crosses an expert boundary.

The [native replay](replay.cpp) uses linker wrapping to change the row selection only for singleton continuation calls. It leaves the prompt, original mapped MXFP4 reductions, Q8_0 projections and model history unchanged. It makes no runtime source changes. The [earlier matrix study](../findings.md) favored 480 on its synthetic singleton graph, and the [paired-input model study](../model/README.md) compared widths on two-ID verification graphs.

## Guarding the comparison

The [saved history](../routes/database.json) starts with the 32 IDs of the [database prompt](../../oss-assistant/raw/control.json) and continues with 64 previously delivered greedy IDs. The independent b13171 CPU checker and the mapped optimized checker agree on every next-token score. The 64th continuation vector predicts the token after the saved answer. Each pass also checks the final prompt vector against the [direct server proof](../../oss-assistant/raw/proof.json). Replaying a fixed history excludes the sampler, tokenization, user-visible streaming and time spent loading the model.

Each pass clears KV and recomputes the prompt with the same 1,024-position context, 256 batch and 256 microbatch. The last layer of the prefill has only one requested output. Each worker must therefore see exactly 69 width-32 expert projections at the default prompt grain and three cropped singleton projections on the original queue. The override starts only after the prompt completes. All 4,608 subsequent projection calls per worker must have exactly one input ID. A different width or changed dispatch count stops the run.

The [proof](raw/decode61-proof.json) uses an extra wrapper on the actual MXFP4 row calls. For every selected expert it checks the mapped base, row stride, claimed row count and ownership bitmap, rejecting duplicates or missing work. Each warm-up also checks every layer, projection order, activation shape and selected expert count. The [timing executable](raw/decode61-time.json) omits the per-claim wrapper. It retains the same projection-level checks in both arms and repeats both warm-ups before the measured rounds. Every pass checks every raw logit for finiteness and compares all winners, per-row FP32 SHA-256 digests and the aggregate stream digest to the independent control.

The timer surrounds one model call plus synchronization. Each pass sums 64 such intervals. Copying logits to a preallocated buffer and computing hashes happen outside the timed intervals. Eight balanced pairs alternate the two execution orders within a single process. The three CPU workers have separate strict affinities to logical CPUs 0, 2 and 4. The [proof transcript](raw/decode61-proof.txt) and [timing transcript](raw/decode61-time.txt) include process counters. Treat these as paired observations on one shared VM and one input history.

## Offline verification

Run from this directory with Python 3.11 or newer. The checker uses the published route history, its validators and the direct server proof elsewhere in this repository. It also checks the link receipt, reproduces both transcripts and regenerates the [results table](measurements.md) in memory.

```bash
python3 -BS archive.py
python3 -BS test_single.py
python3 -BS test_archive.py
sha256sum -c SHA256SUMS
```

The [manifest](manifest.json) records the model, binary, static archive and input identities. The [original launcher](raw/original.sh) and [link receipts](raw/build.sha256) preserve the measurement host's paths. The [static libraries](archives.sha256) came from a build tree with the same src, scripts, tests and Makefile as commit `522acd69fb19095d27988436a9ba377ac66cd4097f841fdd26bf48eebe56a384`. The object IDs and the eight relevant runtime file hashes appear separately to distinguish source identity from executable identity.

## Reproduce on a fresh Linux machine

Use a Linux x86-64 host with AVX-512 VNNI, CPUs 0, 2 and 4 available, GNU-compatible linker wrapping, OpenSSL development headers, Python 3.11 or newer, the [desktop build prerequisites](../../../../DESKTOP.md), and enough memory to map the original [GPT-OSS 20B GGUF](../../mxfp4.md). Its SHA-256 must equal `27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901`.

Start in a checkout containing this report. The following uses a temporary source export, preserves the published checksums, and generates separate receipts for the local build. Supply the absolute path of your GGUF in `MODEL`.

```bash
set -euo pipefail
: "${MODEL:?Set MODEL to the absolute path of gpt-oss-20b-MXFP4.gguf}"
study=results/desktop/mxfp4-tickets/single
work=$(mktemp -d)
git archive 522acd69fb19095d27988436a9ba377ac66cd4097f841fdd26bf48eebe56a384 src tests scripts | tar -x -C "$work"
mkdir -p "$work/results/desktop/mxfp4-tickets/model" "$work/results/desktop/oss-assistant"
cp -R "$study" results/desktop/mxfp4-tickets/routes "$work/results/desktop/mxfp4-tickets/"
cp results/desktop/mxfp4-tickets/model/study.py "$work/results/desktop/mxfp4-tickets/model/"
cp -R results/desktop/oss-assistant/raw "$work/results/desktop/oss-assistant/"
cd "$work"
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git .deps/llama.cpp
cmake -S src/desktop -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux --target llama-server --parallel 3
mkdir local-runs
d=local-runs/single
python3 -BS "$study/fresh.py" "$d"
bash "$d/build.sh" build/decode61
bench=(taskset -c 0,2,4 python3 -BuS "$d/run.py" --model "$MODEL")
"${bench[@]}" --phase proof --out "$d/proof.json"
"${bench[@]}" --phase time --proof "$d/proof.json" --out "$d/time.json"
python3 -BS "$d/run.py" --audit "$d/time.json" --proof "$d/proof.json"
```

[The fresh-build helper](fresh.py) verifies all eight source files and the archived control identities, then updates the private copy of the static library receipt and its digest. The timing run requires a matching proof from that build. Neither process uses a GPU, a drafter or a multi-token continuation graph.
