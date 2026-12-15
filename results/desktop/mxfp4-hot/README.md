# A bounded cache for GPT-OSS expert weights on AVX-512 CPUs

**Packing the most frequently repeated experts helped late in a favorable synthetic run, but the copy cost was substantial.** With two of four selected IDs fixed, the cache ran 1.188× as fast during steps 9–32, winning three of four processes. Across all 32 steps including conversion, the ratio was 1.027× with two wins. The cache never recovered the initial cost in two launches. The results depend on which arm started first. See the [measurements](tables.md) for all available controls, launch orders and full-model evidence.

This is an experimental [patch](candidate.patch) to an earlier Linux CPU build. It leaves the default off. The synthetic figures do not measure answer latency or generated tokens per second.

## Why try this

Joy Zhang’s [STBLarge technical report, Section 2.2 and Table 2](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf) describes slots for routed experts in a CUDA inference engine that loads missing experts from SSD. It uses decayed selection counts to choose a victim among least recently used slots. Section 4.2 discusses scheduling reads in pieces. The [CPU read-ahead study](../read-ahead.md) explored that I/O question.

Here the original GGUF stays mapped. A separately implemented CPU cache keeps a second, interleaved copy of selected **matrix weights** in RAM. A decaying count controls admission. A full slot keeps its first assignment for the lifetime of the model, avoiding repeated conversions and eviction races. This can be wasteful when the subject changes. The linked GGML backend continues to compute all four expert contributions.

The [earlier whole-model x8 trial](../mxfp4-mapped/README.md) converted the full expert bank at startup. Its 32-input, 32-output test increased median launch-through-reply time from 7.31 to 13.86 seconds. The [activation-panel trial](../mxfp4-panel/README.md) reused Q8_0 inputs within a single expert product. Here the cache persists across requests and retains MXFP4 weights. The cached path also prepares a worker-local activation panel for its strips. Timings therefore include changes to both weight layout and activation preparation. Compare arms within this experiment, since the other trials used different schedules.

## How the CPU cache works

- The model loader checks a single mapped OpenAI MoE file, 24 layers, 32 experts per layer and 4 selected experts. It requires 72 original CPU_Mapped MXFP4 tensors with 2,880 inputs and 2,880 rows per expert, in the backing mapping. Every descriptor is checked before any cache is attached. Keep the mapped file immutable for the entire run.
- Each gate, up and down projection has one or two private slots. Each slot holds 4,406,400 bytes in groups of eight rows. One slot per projection reserves 317,260,800 bytes, two reserve 634,521,600 bytes, plus descriptors and alignment. Storage is allocated without filling it. Conversion touches the copy pages when an expert is admitted. This does not remove the original mapped pages.
- For eligible singleton products, worker zero adds a vote for an ID selected exactly once. Absence or duplication removes a vote down to zero. Four votes admit an ID in these runs. Ties resolve in ascending expert ID order. Separate model loads use separate storage.
- Each matrix has 45 strips of 64 rows. On first use, a worker claims a strip, interleaves the original codes and scales, publishes the immutable bytes, then runs the two-chain AVX-512 VNNI kernel. A concurrent reader encountering a strip under construction resumes raw work. A competing update can skip voting. The branch for an already published strip uses the same arithmetic. The original GGML ticket queue and expert routing stay in place.
- The experiment requires `LLMCPU_STOCK=0`, `LLMCPU_MX_CACHE=1` or `2`, and the AVX-512 VNNI pair kernel. `LLMCPU_MX_CACHE_MIN` accepts thresholds 2–64 and defaults to 4. Multi-input graphs, explicit nonzero MXFP4 strip overrides, NUMA scheduling, more than eleven workers, reference mode, additional scaling tensors, invalid scales and exceptional signed activation bytes stay on the regular path. This is a Linux x86-64 experiment.

## Evidence and limits

**Native tests.** The [graph checker](check.cpp) allocates read-only synthetic banks, checks one and three workers, shared and four-input activations, reference and prompt paths, repeated and inactive IDs, descriptor identity, conversion boundaries and three threads contending for the same strip set. It compares each score with the linked GGML row dot. The [recorded build log](native.log) covers capacities two and one. Eight bypass processes exercised the absent option, stock mode, disabled AVX-512, disabled pairing, an invalid capacity and three invalid admission settings. Counts include comparisons during both contention tests. Exact contention counts can vary with interleaving.

**Synthetic traffic.** Each [graph](flow.cpp) has 72 independent expert products. Nine anonymous banks supply disjoint selections to eight projections each. Each arm addresses 1,269,043,200 bytes of logical weights per step. This is a logical data volume, without measurements of DRAM traffic or SSD reads. One pass warms each graph before cache attachment. The arms share one strict three-worker pool on guest CPUs 0, 2 and 4 and alternate which runs first each step. Every pair checks all 829,440 FP32 outputs and samples 864 row dot products. The clocks surround graph computation. The total adds the cache binding interval. Input changes, poisoning outputs and comparisons are outside these clocks.

The first eight steps keep two IDs fixed and alternate changes to the other two. Step four converts both admitted matrices in every projection. Its median excess was 160.63 ms in the first cohort, including any variation in the underlying graph times. Reuse starts after conversion. In the drift sweep, zero, one or two of those fixed IDs continue after step eight. The diagnostic counts selections of packed IDs and checks that all 45 strip states are ready. It does not record individual instruction counts.

**Recorded routes.** An [offline simulation](admission.py) uses the independent [singleton GPT-OSS continuation](../mxfp4-tickets/routes/README.md). With two slots and threshold four it estimates 2,847 reuses among 18,444 selected matrix visits, or 15.44%. Filling 141 slots would require 592.5 MiB of copies. Even choosing two permanent slots with advance knowledge of this entire history allows at most 21.73% subsequent reuses if each builds on first use. The calculation includes the cropped final prefill layer. The actual service benchmark has its own prompt, counters and score checks.

**Model protocol.** The [runner](run.py) uses a single [11.28 GiB GPT-OSS 20B GGUF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/tree/41e8a94d15d62070b36cf4553a0250717ecf46b8). The measured VM exposes an AMD EPYC 9V74 and has a 16 GiB memory limit. The launcher hashes the file, which can warm OS pages. Both accelerated arms use the same binaries, three CPU workers, zero GPU layers, original mapped weights and disabled startup probes. The controls disable the expert cache. The candidate requests two slots and four votes.

The independent b13171 checker, mapped control and candidate must match every input, top ID, FP32 row digest and full stream digest. The step case checks 16 singleton rows after 32 prefix IDs. Full checks 456 positions across nine chunk lengths. It has one singleton graph and no admissions. Those two references also match the earlier [activation-panel checks](../mxfp4-panel/raw/). Server timings require both proofs. An instrumented candidate process verifies conversions and reuse separately. Four alternating process pairs then run each uninstrumented arm twice per process, with no server warm-up, prompt reuse or token proposals. Every request uses 32 prompt IDs and 128 generated IDs. The second request can use the first request’s packed matrices. A separate history run checks the last 127 decisions against the same generated history and must match the diagnostic cache counters. The first ID came from prefill.

## Offline verification

Run from the repository root with Python 3.11 or later. The [manifest](manifest.json) binds the [build](build.json), helpers, reports, logs, launch journals and tables. The patch uses empty lines for two blank context lines. The verifier restores their one-space diff prefixes in memory and checks the author’s original SHA-256. All five patched source hashes must agree. Offline verification checks retained evidence and arithmetic. It cannot reconstruct original FP32 arrays from their digests.

~~~bash
p=results/desktop/mxfp4-hot
python3 -BS "$p/verify.py"
python3 -BS "$p/archive.py"
python3 -BS "$p/test_archive.py"
python3 -BS "$p/fixtures.py"
python3 -BS "$p/test_runner.py"
~~~

For additional original records, use `archive.py --add` with the JSON paths. Each requires its adjacent same-stem log. Model records also require the original `.json.rows` journal. The importer verifies it byte for byte before retaining its digest. `journal.py --detached` regenerates the journal digest from an archived model report. Use `archive.py --complete` to require both traffic sweeps and all four model cases.

## Reproduce in a fresh directory

Use Linux x86-64, AVX-512 VNNI, CPUs 0, 2 and 4, GNU C++ 14.2 and the [desktop build dependencies](../../../DESKTOP.md#linux-x86-64). Keep the CPU free for one experiment at a time. The [build script](build.sh) exports the pinned revision, applies the study patch in a new directory and builds both the CPU and reference checker. It uses the existing upstream clone if available. The [native recipe](native.sh) builds and executes the graph guards. New executable hashes can differ. Use the local auditors below for new captures.

~~~bash
set -euo pipefail
p="$PWD/results/desktop/mxfp4-hot"
work=$(mktemp -d)
b="$work/build"
out="$work/mxhot53"
bash "$p/build.sh" "$b"
probe=(taskset -c 0,2,4 python3 -BuS "$p/flow.py" --binary "$b/native/flow" --steps 32 --rounds 4)
"${probe[@]}" --out "$out-best.json" >"$out-best.log" 2>&1
"${probe[@]}" --drift --out "$out-drift.json" >"$out-drift.log" 2>&1
python3 -BS "$p/flow.py" --audit "$out-best.json"
python3 -BS "$p/flow.py" --audit "$out-drift.json"
~~~

For the model runs, use the same shell. Place the pinned file in `$b/source/models` or use the fetcher below.

~~~bash
python3 "$b/source/scripts/fetch_desktop.py" gpt-oss-20b
run=(taskset -c 0,2,4 python3 -BuS "$p/run.py" --repo "$b/source" \
     --bin-dir "$b/candidate/bin" --reference-dir "$b/reference/bin")
proofs=(--step "$out-step.json" --full "$out-full.json")
"${run[@]}" step --out "$out-step.json" >"$out-step.log" 2>&1
"${run[@]}" full --out "$out-full.json" >"$out-full.log" 2>&1
"${run[@]}" time "${proofs[@]}" --prompt 32 --steps 128 --repeats 1 --rounds 4 \
    --out "$out-time.json" >"$out-time.log" 2>&1
"${run[@]}" history "${proofs[@]}" --timing "$out-time.json" \
    --out "$out-history.json" >"$out-history.log" 2>&1
python3 -BS "$p/audit.py" "${proofs[@]}" --timing "$out-time.json" --history "$out-history.json"
python3 -BS "$p/journal.py" "$out"-{step,full,time,history}.json
~~~
