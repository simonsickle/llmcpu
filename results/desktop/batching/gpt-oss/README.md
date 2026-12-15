# Independent GPT-OSS 20B requests on AVX-512 CPUs

[Results by arm](summary.md) · [Input fingerprints](sources.json) · [Report hashes and commands](manifest.json)

The first four-slot run delivered the same 76 token IDs as one slot. All 76 hashes of the 201,088-value FP32 vocabulary vectors matched, covering 15,282,688 values per arm. The ordered scheduler used 34 model calls for the eight requests, including eight separate prompts. One slot used 76. The score runs include extra work for hashing and per-layer checks. Only separate timing runs can establish throughput or latency effects.

On the [sliding-window workload](summary.md), the same model matched all 76 IDs and all 15,282,688 scores using 35 calls against 76. Of the 62 generation positions processed in groups, 25 fell below position 128 and 37 reached or crossed that attention boundary. Each of the 21 groups passed 24 layer checks.

In the four-arm short-prompt check, ordinary parallel scheduling used 24 calls. It reproduced the 76 output IDs, but 60 full score rows differed from single-slot generation on identical histories. Serializing the work inside the parallel server restored all 76 rows and used 76 calls. Ordered generation also restored all 76 rows and used 36 calls. The number of groups can vary because a slot takes new work as soon as it finishes.

## What the comparison measures

Eight unrelated prompts run through one local HTTP server at a time. The prompts use the repository's prose, JSON, merge, UTF-8, trace, order, join and sort examples. Output budgets are 6, 13, 8, 11, 7, 12, 9 and 10 tokens, respectively. Sampling is greedy on the host with seed 1 and EOS ignored. A worker gets the next waiting job as soon as its current request finishes. Each job keeps its own token history. A group combines one generation step for each of several requests. A single request cannot use this parallelism for consecutive tokens.

| Arm | Server behavior | Check |
|---|---|---|
| solo | One slot | Reference for all eight requests |
| native | Ordinary parallel scheduler | Retain all score and ID differences |
| serial | Parallel server with serialized model calls | Match solo |
| exact | Separate prompt calls with ordered generation across adjacent active slots | Match solo |

The [summary](summary.md) lists all measured arms for each run. A missing arm means the run omitted that control. A score mismatch through the first changed output ID compares identical input histories. Later scores can differ because the model has already received different tokens. A changed ID disqualifies a paired throughput claim for that arm. Identical IDs alone cannot establish identical FP32 scores.

The measured host was an AMD EPYC 9V74 Linux x86-64 VM. Both worker pools used three workers on CPUs 0, 2 and 4 with mask `0x15`. Each server used the original mapped MXFP4 GGUF, AVX-512 VNNI, zero GPU layers, flash attention, 256 positions per slot, separate FP16 KV streams, eight HTTP threads, no repacking, prompt cache, context shift, draft model or startup warmup. Both full and sliding-window caches used the same partial rollback policy. The sliding window covers 128 positions. The optional `swa` workload extends the eight prompts to 119, 122, 125, 128, 121, 123, 127 and 137 tokens and requires grouped operations on both sides of 128.

Each fresh server gets four-token probe requests before and after the eight jobs. The one-slot server repeats the probes to match the number of parallel slots. The launcher verifies slot and prompt ownership, stream delivery, sampler settings, prompt and output counts, refill activity and server counters. During score runs it checks every emitted score digest against the expected slot, position and prompt flag. Every grouped call must record 24 sink-attention checks, 24 FP32 router calls, 97 Q8_0 projections including the vocabulary head and 72 MXFP4 expert operations. Histograms count distinct expert matrices for the gate, up and down projections. The logical byte estimate counts a distinct matrix once per generation graph and excludes prompts and probes. It cannot measure cache hits, physical bandwidth or disk traffic.

The retained reports contain prompt and response hashes, score-vector hashes, grouped slot positions and operator counts. They omit the underlying logits, raw HTTP streams and temporary server trace. The offline auditor rechecks per-case digests, stream order, grouped positions as subsequences of the corresponding slot histories, control parity, all retained counters, transcript contents and the timing link. Full stream reconstruction requires a fresh replay.

Timing disables score hashing and grouped probes. It rotates the launch order and prompt order across four rounds. Wall time starts at the client worker barrier and ends when the final request finishes. IDs/s includes serving the prompts and queue turnover. First-token latency starts when a request begins. Completion includes queue wait. Rates and wall times are medians across rounds. Latencies pool requests across rounds and p95 uses the nearest rank. The paired ratio is the median of one-slot wall time divided by the arm's wall time in the same round. Timings exclude process setup, warmup and reset probes. The model hash check can warm file pages. Peak RSS covers the whole server process.

## Verify without a model

Use Python 3.11 or later from the repository root. These checks use the standard library and the fingerprinted [shared queue validator](../../../../tests/slot_audit.py). If the checkout has newer helper files, set `OSS_QUEUE_ROOT` to the isolated source export described below.

~~~bash
study="$PWD/results/desktop/batching/gpt-oss"
python3 -BS "$study/audit.py"
python3 -BS "$study/test_archive.py"
python3 -BS "$study/fixtures.py"
python3 -BS "$study/proof.py" "$study/raw/oss50-quick.json"
python3 -BS "$study/review.py" "$study/raw/oss50-quick.json"
~~~

For a matched timing check append the timing JSON after its score JSON in the last two commands. The byte hash of the entire original score file must match, including whitespace. The auditor also requires identical server and model hashes, workers, policies, prompts, output budgets, reference responses and probe on both runs.

## Reconstruct the measured inputs

The study used an isolated experimental server based on revision `800ef18`. The [source reconstruction](candidate.py) and [admission check](gate.inc) regenerate its exact unified diff in memory. [inputs.py](inputs.py) checks the hash of that diff and both sides of all four edits before applying them to a disposable export. The [build inputs](sources.json) record the base commit, candidate tree, server hash, pinned llama.cpp revision and original driver fingerprints. The [manifest](manifest.json) separately pins the portable versions of these scripts. A fresh build may have a different executable hash. Pair new timings with a score run from that same build.

The measured request helpers differ from the released revision only in the Qwen3 worker-limit registration in `scripts/local.py`. The copy step reconstructs that exact helper snapshot separately. Both the released and measured variants are accepted only after hash checks. The portable replay supports an explicit model path. Its workload and request accounting use the released [request driver](../../../../tests/slot_replay.py).

Use a Linux x86-64 host with AVX-512 VNNI, Git, CMake 3.24 or newer, Ninja and a C++17 toolchain. The measured compiler was GNU 14.2.0. The following commands create fresh source and output directories. Use the same CPU list for a directly comparable replay.

~~~bash
set -euo pipefail
study="$PWD/results/desktop/batching/gpt-oss"
work=$(mktemp -d)
base=800ef181599e6076f84b055275e0b6ebe4d3acce5fd5228023848c9ae5fc96da
git archive "$base" src/desktop scripts tests | tar -x -C "$work"
python3 -BS "$study/inputs.py" "$work" --helpers "$work/helpers"
export OSS_QUEUE_ROOT="$work/helpers"
python3 -BS "$study/inputs.py" "$work" --patch "$work/candidate.patch"
python3 -BS "$study/inputs.py" "$work" --apply
python3 -BS "$study/inputs.py" "$work" --applied
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git "$work/.deps/llama.cpp"
cmake -S "$work/src/desktop" -B "$work/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF
cmake --build "$work/build" --target llama-server --parallel 3
binary="$work/build/bin/llama-server"
server_sha=$(sha256sum "$binary" | cut -d' ' -f1)
~~~

Use an existing verified [GPT-OSS 20B MXFP4 GGUF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/tree/41e8a94d15d62070b36cf4553a0250717ecf46b8) or use the exported `scripts/fetch_desktop.py gpt-oss-20b` to obtain it. The driver verifies all 12,109,566,624 bytes against the pinned SHA-256 before serving. Set `gguf` to that file. Run one benchmark process at a time.

~~~bash
export OPENBLAS_NUM_THREADS=1
out="$work/output"
mkdir "$out"
python3 -BS "$study/audit.py" --commands > "$work/replay.sh"
source "$work/replay.sh"
python3 -BS "$study/audit.py" --fresh "$out"/oss50-*.json
~~~

The generated commands use the selected server hash, one fresh output file per run and the matching new score proof for each timing. The fresh check validates the new records without modifying the published archive. It does not compare runtimes from different systems.

## Extend the recorded series

Only original-server captures with the recorded settings belong in this series. For an additional run, retain the launcher output beside the JSON, with the same stem and a `.log` suffix. Pass one or more new JSON paths to `audit.py --add`. Existing bytes, source hashes and the generated summary must verify first. The importer checks each named workload, transcript, arm and proof link before adding any files. It refuses to replace an earlier report with different bytes. Recheck with `audit.py` after importing.
