# Reading expert weights from disk

**Use `--weights stream` for Granite MoE on Linux.** When the [pinned package](../../scripts/fetch_desktop.py) has a prepared pack, the Linux launcher now selects it automatically. Only 37.1 MiB of the 577.1 MiB pack holds dense tensors needed by every token. Requesting those pages at startup gives the OS time to bring them in. The model selects its experts as usual, then the runtime requests their projections. No expert is dropped or substituted.

In eight rotating trials per prompt, this reduced median time from process launch to first token on all three prompts. The [short question](read-ahead/short.json) fell from 399 to 311 ms against the previous selective reader. Across matched rounds it finished the 16-token answer **1.16× faster**. On a tiny prompt, the first token arrived earlier but the improvement in completion time was negligible.

## Results

Each cell gives **first token / 16th token** in milliseconds from process launch. Columns use separate runs with the indicated prompt. Medians across eight rounds can differ from the median of the within-round ratios.

| Weight access | [“The”](read-ahead/tiny.json) | [Short question](read-ahead/short.json) | [Python function](read-ahead/code.json) |
|---|---:|---:|---:|
| Packed, ordinary page faults | 547 / 848 | 627 / 834 | 616 / 815 |
| Adaptive, whole pack in background here | 374 / 577 | 394 / 590 | 444 / 668 |
| Previous stream, selected experts only | 277 / 538 | 399 / 613 | 484 / 729 |
| **Stream, dense first** | **187 / 567** | **311 / 534** | **398 / 609** |
| Background worker, demand only | 263 / 568 | 465 / 711 | 386 / 611 |
| Demand plus route history | 189 / 492 | 321 / 646 | 375 / 671 |
| Demand plus next gate | 213 / 576 | 443 / 689 | 373 / 670 |
| Demand plus highest-ranked unseen expert | 185 / 500 | 335 / 578 | 555 / 838 |

| Stream vs previous stream | “The” | Short question | Python function |
|---|---:|---:|---:|
| Median paired first-token speedup | 1.40× | 1.29× | 1.13× |
| Median paired completion speedup | 1.01× | 1.16× | 1.12× |
| Server read MiB before | 488.5 | 557.7 | 555.4 |
| Server read MiB after | 415.7 | 539.4 | 529.6 |
| Warm repeat ms before / after | 185 / 202 | 249 / 252 | 278 / 277 |

Against the previous automatic choice of adaptive access, median paired first-token speedups were 2.19×, 1.21× and 1.18×. Completion speedups were 1.08×, 1.10× and 1.16×. An already warm model can behave differently. The repeat requests show no consistent advantage from prefetching.

## Testing the STBLarge idea

[STBLarge's technical report, §4.2](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf) describes priority scheduling and a limited budget for predicted reads. It studies GPU inference with an SSD expert cache. Here we tested independent CPU code using ordinary memory mappings, page-residency checks and advisory OS calls. [Section 4.4 inspired a separate verification experiment](row-forecast.md).

The [experimental reader](../../src/desktop/expert_reads.hpp) groups projections of a layer. A new routing replaces pending work. Already submitted OS hints may still finish. Demand requests use pieces of at most 256 KiB. In the prediction modes, the caller submits the selected projections first and lets a worker hint up to 512 KiB for a single next expert. A prediction affects only page availability.

The [next-gate predictor](../../src/desktop/read_router.hpp) uses a separate eight-bit approximation of the following layer's routing matrix and a snapshot of the current feed-forward input. AVX-512 VNNI evaluates sixteen candidate scores together. The model still uses its own full gate and exact selected weights. On the shortest prompt, the top guess matched **2,026 of 2,042** actual selections across all launches and repeats. Many of those weights were already present. The median amount hinted for predictions was just 22.5 MiB. History-only guesses matched 4,832 of 5,688 selections and issued zero speculative bytes on the median run.

Restricting guesses to previously unseen experts in the estimated top eight raised speculative hints to 70.5 MiB and reduced accuracy to 1,007 of 1,175. The paired completion speedup over dense-first stream was 1.11× on the tiny prompt, 0.96× on the short question and 0.78× on code. These mixed results keep prediction **opt-in**. A large model that cannot fit in RAM, a different CPU or a different SSD may change that tradeoff.

## What the checks cover

- The Linux test host was an AMD EPYC 9V74 VM with 16 GiB of RAM, three workers on CPUs 0, 2 and 4, context 2,048 and no GPU. It can hold the whole model. Only the prepared pack was advised away before each launch. All 192 launches reported zero resident pack pages before server start. The GGUF, device caches and storage behind the VM could remain warm.
- The runner makes two identical uncached requests per launch and requires matching input and output hashes across modes. All 384 requests matched their respective references. They use raw completions of 16 tokens even after an end token, so they test equal work and do not grade text. A [warm full-score check](read-ahead/checks.json) matched **22,414,680 FP32 logits** in seven weight and prediction configurations. That run issued no speculative reads.
- A [second check with cold pack pages](read-ahead/active.json) used a one-token prefix and 16 singleton inputs. All eight modes started with zero pack pages resident and matched on all **786,480 scores**, inputs and top tokens. The next-gate reader issued 34.5 MiB of forecast hints and matched 279 of 280 guesses. The unseen-expert reader issued 91.5 MiB and matched 164 of 190. Disjoint routes from a multi-token prompt no longer train single-token history. The timings above predate this refinement to the opt-in predictor.
- `/proc/<pid>/io` counts reads charged to the server, which includes reads outside the pack. These figures do not measure physical SSD traffic. Hint counters measure submitted ranges and can count repeated bytes. Forecast counts cover the entire process, including the warm repeat.
- The [scheduler tests](../../tests/expert_reads.inc) cover interrupted queues, delayed callbacks, stale predictions, activation lifetime, demand priority and shutdown. Separate [routing tests](../../tests/read_router.inc) check scalar and AVX-512 scoring. A sanitizer run exercised 50,000 randomized bounded schedules per backend.

## Reproduce on Linux

Close other servers using this pack before `--drop-pack`. The benchmark checks and locks the prepared files and requests eviction of just those files. The lock is advisory. Omit the flag to test the currently cached pages.

```sh
python3 scripts/fetch_desktop.py granite-moe
python3 scripts/prepare_weights.py granite-moe
taskset -c 0,2,4 python3 scripts/bench_reads.py granite-moe --threads 3 \
    --scores-only --steps 16 --drop-pack --out local-runs/granite-scores.json
for prompt in tiny short code; do
    python3 scripts/bench_reads.py granite-moe --threads 3 --mask 0x15 \
        --steps 16 --prompt "$prompt" --rounds 8 --drop-pack \
        --out "local-runs/granite-$prompt.json"
done
```

Each report contains workload text, model and pack SHA-256, the rotation order, resident-page counts, durations, page faults, read bytes, reader statistics and output digests. The [runtime guide](../../DESKTOP.md) lists the controls.

## Reading GPT-OSS without a pack

The [GPT-OSS 20B GGUF](mxfp4.md) takes 11.28 GiB. Each layer selects four of 32 experts per token. The [new reader](../../src/desktop/raw_demand.hpp) uses those actual choices to request the gate, up and down matrices together. The first projection takes priority. The next two skip duplicate hints if the selections agree. A single token uses 1,269,043,200 logical expert bytes across 24 layers. The dense weights add more traffic.

On Linux, the reader checks page residency with `mincore` and issues `MADV_WILLNEED` in ranges covering up to 2 MiB. It borrows only validated CPU mappings during the current graph. Missing projections, an unsupported layout or an unavailable owner fall back to the previous reader. Hints affect only page availability. The runtime keeps the same matrix layout and the model retains every selected expert.

### Initial cold launches

Three rotating rounds per prompt used three CPU workers on the same 16 GiB VM. Each server started with **zero resident GGUF pages** and received the same uncached request twice. The first two timing columns start at launch. Reads are the Linux process's `read_bytes` count through the end of the first request, which includes other files. The last column times the repeat alone. Every one of the 36 requests returned the same eight output IDs as its respective control.

| Prompt | Reader | First token (s) | Finish (s) | Read (GiB) | Warm repeat (s) |
|---|---|---:|---:|---:|---:|
| [The](read-ahead/oss-tiny.json) | Mapped | 4.314 | 6.005 | 10.38 | 0.706 |
| | Per projection | 2.004 | 4.496 | 9.11 | 0.740 |
| | Per layer | 2.251 | 3.782 | 4.99 | 0.756 |
| [Short question](read-ahead/oss-short.json) | Mapped | 4.535 | 5.423 | 10.69 | 1.016 |
| | Per projection | 3.062 | 3.908 | 9.20 | 1.052 |
| | Per layer | 2.241 | 2.956 | 7.10 | 1.239 |

Per-layer hints beat ordinary mapping by **1.51× and 1.82×** for median paired completion time on the two prompts. Against the prior per-projection hints, the corresponding gains were **1.07× and 1.30×**. The per-projection reader reached the first token sooner on the shortest prompt. Warm repeats favored plain mapping on the short question. This is why per-layer hints are opt-in. The GGUF fits in RAM here. Device caches and the host filesystem could stay warm. These measurements cannot predict performance when RAM is exhausted.

### Six-round follow-up

The next run used the same three workers, original GGUF and eight generated tokens. It rotated launch order six times on each of three prompts. The layer reader finished sooner than mapping in **18 out of 18** cold pairs and sooner than the per-projection reader in **15 out of 18**. All 54 servers started with zero resident GGUF pages. The two requests to each server gave 108 matching outputs.

The first three columns show median launch-to-completion times in seconds. The speedups are medians of ratios within each round. The last column compares the second request alone with mapping.

| Prompt | Mapped | Per projection | Per layer | vs mapped | vs projection | Warm vs mapped |
|---|---:|---:|---:|---:|---:|---:|
| [The](read-ahead/oss-repeat-tiny.json) | 5.675 | 4.706 | 3.752 | 1.54× | 1.20× | 0.84× |
| [Short question](read-ahead/oss-repeat-short.json) | 6.634 | 5.821 | 4.354 | 1.51× | 1.44× | 1.10× |
| [Code](read-ahead/oss-repeat-code.json) | 7.039 | 5.392 | 5.076 | 1.40× | 1.05× | 0.85× |

On the code prompt, median process reads fell from 10.77 GiB with ordinary mapping to 8.36 GiB with per-layer hints. Major faults fell from 880 to 174. The first token improved in all 18 cold pairs against mapping. On the one-word prompt the per-projection reader reached the first token sooner in three of the six rounds. The extra checks for missing pages can cost time when data is already cached.

In a [separate warm launch test](read-ahead/oss-warm-short.json), all nine servers started with 2,956,438 GGUF pages resident. The short question finished in 1.970 s with mapping, 1.878 s with per-projection hints and 1.971 s with per-layer hints. These are medians from three rounds. All 18 outputs matched.

### Which reader to use

For a cold GPT-OSS queue on Linux, use the [current-layer reader with prefix reuse](../../DESKTOP.md#gpt-oss-queues). In a [four-question comparison](batching/prefix-blocks/gpt-oss/layer-queue/summary.md), all four pairs finished sooner. Median time including server startup and shutdown fell from 34.37 to 27.78 seconds. Both settings reused the same 512 prompt tokens. The first complete answer arrived sooner in three of four pairs. For a model already in memory, also try ordinary mapping.

Two follow-ups tested whether the reader could benefit from knowing which ranges were already in memory. Both used the same one-token prompt twice, with eight output tokens per request and no prompt reuse. Each comparison matched 3,217,408 vocabulary scores per setting. The table shows the primary interval for each study, from the first to the eighth token. Each study had its own control runs.

| Change to current-layer reads | Request | Control median | Trial median | Median paired speedup | Trial wins |
| --- | --- | ---: | ---: | ---: | ---: |
| [Start some workers on resident experts](read-ahead/ready/summary.md) | First, cold | 1.565 s | 1.661 s | 0.975× | 2/6 |
| [Skip checks on recently used ranges](read-ahead/recent/summary.md) | Repeat | 0.655 s | 0.680 s | 0.949× | 2/6 |

Reordering had 119 opportunities in 168 layer selections on the cold decode. The second experiment avoided 3,072 of 5,856 window checks on the repeat. A separate observation run found all those ranges resident when checked. Neither change improved its primary interval consistently, so both remain experiments.

### Reusing GPT-OSS when only part of the file fits

The [longer rewind test](batching/prefix-blocks/gpt-oss/extended/summary.md) used ordinary mapped weights on both sides. It tested how much prompt work the CPU could skip with a smaller file cache. Neither side asked the operating system to evict weights or requested the current-layer reader.

The Linux memory limit was 16 GiB. Shared memory, including temporary build files, accounted for 6.40 GiB before the trial and 6.40 GiB after it. The machine had no swap. The [two samples](read-ahead/rewind-memory.json) leave at most 9.60 GiB before launch for **everything else**, including the 11.28 GiB GGUF. Neither sample is a per-process peak. A desktop with more free RAM can behave differently.

Each row is one pair in the [original timing log](batching/prefix-blocks/gpt-oss/extended/raw/ring195-time.json.gz). Memory columns count GGUF pages present immediately before each launch, using 4,096 bytes per page. The clock includes startup and shutdown.

| Pair | Launched first | Ordinary GiB | Extended GiB | Ordinary seconds | Extended seconds |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Ordinary | 9.17 | 9.02 | 131.88 | 100.70 |
| 2 | Extended | 9.02 | 9.02 | 127.57 | 100.32 |
| 3 | Extended | 9.02 | 9.02 | 129.42 | 86.05 |
| 4 | Ordinary | 9.02 | 9.02 | 155.03 | 115.67 |

Both commands answered four arithmetic questions. The last three prompts included the same directory. The extended setting reused 512 positions twice, reducing total prompt work from 2,386 tokens to 1,362. Median time for the last two answers fell from 77.97 to 40.45 seconds. The first answer came later on the median run, at 17.90 seconds versus 13.89. The extended setting finished the whole command sooner in all four pairs, with a median of 100.51 seconds versus 130.65. The [cold queue study](batching/prefix-blocks/gpt-oss/layer-queue/summary.md) used shorter prompts and a different initial cache state. The two ratios cannot be multiplied to predict a combined result.

### Starting the current layer sooner

The [down-projection experiment](read-ahead/down/README.md) tests a second idea from STBLarge §4.2. Once the gate and up matrices have been requested, the other CPU workers can start computing while one worker checks the down matrix. The schedule keeps the same selected experts. On a GPT-OSS 20B prompt with simulated cold pages, it moved 1,291 of 3,873 page checks past the worker barrier. The fixture verified the same addresses and lengths in the same order for cold, warm and mixed memory states. These counts describe the work that can overlap. They do not predict a speedup on a particular SSD.

The [live GPT-OSS diagnostics](read-ahead/down/live/summary.md) saw 23 eligible layers on the code prompt and none on the one-token control. The code run deferred all 23 down submissions and kept the same output IDs. Synchronous submission took 963 ms on the first cold run and 271 ms on a separate run of the same question. The repeated prompts needed less than 2 ms. These instrumented samples show why cold and warm requests need separate comparisons.

The [full-vocabulary check](read-ahead/down/live/summary.md#full-vocabulary-checks) observed 59 deferred submissions and matched 91,696,128 scores per path across 456 positions. In the separate 16-step decode check there was nothing to defer. All 3,217,408 scores per path still matched. The selection rule targets multi-token prompts, so even a successful schedule leaves individual generation steps unchanged.

In the [first four cold pairs per prompt](https://github.com/simonsickle/llmcpu/blob/d13439f37bd6eb06084a8096f1c40a02376e373015f64f39e7283a0ca2e6413b/results/desktop/read-ahead/down/paired/summary.md), the deferred reader finished sooner in two code pairs and two short pairs, including setup. The median paired ratios were 0.994× and 1.053×. On the code prompt the first request itself improved in all four pairs, but the ordinary reader finished the second request sooner in three. The one-token control showed a 1.065× launch ratio despite never deferring a read. That variation limits what these comparisons can attribute to the new schedule.

The [eight-pair follow-up](read-ahead/down/paired/summary.md) includes those original pairs. From launch through the last of eight tokens, the deferred reader won three of eight pairs on each eligible prompt. The median paired ratios were 0.918× for code and 0.933× for the short question. The tiny control won five of eight at 1.022× despite never deferring work. The median differences in read bytes and in the amount of data requested through advice were zero on each prompt. Keep the ordinary schedule.

### Predicting the next layer during a disk stall

An experimental Linux build tried the idea from [STBLarge §4.3](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf) on the mapped GPT-OSS 20B file. When the current layer still had cold expert pages, one worker estimated the next layer's expert scores from the current normalized input. It adjusted the scale for the next normalization weights and included the learned router bias. The forecast only selected ranges for disk advice. The model still ran its own attention, router and expert computations.

Each forecast window was 2 MiB. The reader first requested the current layer's real selection, then spent at most a quarter of that hint volume on the next layer. At the next routing decision it checked both the selected expert and whether all pages were already resident, before asking for the next layer's actual weights.

| Cold replay | Proposed windows | Actually needed | Fully resident when needed | Advice issued |
|---|---:|---:|---:|---:|
| [Observe only](read-ahead/forecast-decode.json) | 105 | 101 | 0 | 0 |
| [Issue early advice](read-ahead/forecast-active.json) | 100 | 98 | 96 | 100 |

These were separate cold starts on three workers. The numbers of opportunities differ because the decision depends on how many pages remain cold. The second run issued 200 MiB of predictive advice. Ordinary layer advice fell from 6,113,457,088 to 5,918,524,544 bytes. This measures page readiness and requests made to Linux. It does not establish an end-to-end speedup or physical SSD traffic.

There is a first-token limitation. In both cold score runs, all 18 first-graph opportunities lacked at least one resident routing or normalization tensor. The [short server check](read-ahead/forecast-short.json) also missed all six first-graph opportunities. Only two windows were proposed later in that request and its repeat. Both were selected. One server pair is insufficient to estimate latency.

All 3,217,408 vocabulary scores in each cold replay matched the published mapped control. The [456-position comparison](read-ahead/forecast-full.json) matched all 91,696,128 scores across mapping, ordinary layer advice, observation and prediction. With the file already resident, the predictor sent no requests. These diagnostics used a development binary and its SHA-256 is included in each report.

### Loading router data earlier

A [second diagnostic](read-ahead/router-audit.json) recorded the first missing input to each prediction. In all 17 missed opportunities on the first graph, the next layer's normalization vector was unavailable. This finding led to two independent controls for Linux.

* `LLMCPU_RAW_META=1` [moves 24 router matrices](../../src/desktop/raw_metadata.hpp) to the front of a cold load. Those 8.44 MiB were already part of the dense load. Adding the 24 normalization vectors and biases costs another **273 KiB** in tensor bytes. The loader checks shared pages and skips pages already resident. The cold score trials issued 70 calls covering 8.54 MiB.
* `LLMCPU_RAW_NEXT=observe` runs the [forecast](../../src/desktop/raw_lookahead.hpp) after the layer's own reads have been submitted, while the other workers start multiplying. `issue` also asks Linux for the predicted ranges. It skips mostly warm windows, caps advice at 16 MiB per layer and 25% of the current layer's ordinary hint bytes, and stops after at least eight predictions if precision falls below 75% in that graph. The normal router and demand reads still run.

These options use the original `stream-gguf` layout with `LLMCPU_RAW_DEMAND=1`. The predictor requires at least two workers, 4 KiB pages and a single sequence on the supported 24-layer GPT-OSS layout. It estimates router scores for up to eight rows of a 1–64 row input. Only the first two 2 MiB windows of each proposed expert's first projection are eligible.

| Input with both controls | Mode | Stalls checked | Missing metadata | Proposed | Needed | Needed and fully resident |
|---|---|---:|---:|---:|---:|---:|
| [16 decode positions, cold](read-ahead/router-decode.json) | Observe | 88 | 0 | 187 | 175 | 0 |
| Same | Issue | 86 | 0 | 174 | 162 | 162 |
| [456 positions, cold](read-ahead/router-dropfull.json) | Observe | 46 | 0 | 199 | 193 | 0 |
| Same | Issue | 45 | 0 | 196 | 188 | 188 |
| [456 positions, cache retained](read-ahead/router-full.json) | Issue | 0 | 0 | 0 | 0 | 0 |

The two five-way cold checks began with zero resident GGUF pages for each arm. With the cache retained, 95.6% of the GGUF was resident before the issue arm. All five configurations matched the published mapped reference on the entire FP32 score stream and the input and winning token IDs. That is 3,217,408 scores per decode check and 91,696,128 per 456-position check.

Earlier availability can cost extra I/O. On the cold decode check, ordinary expert advice fell from 5,853.46 MiB with metadata priority alone to 5,533.62 MiB with prediction. Adding 348 MiB of predicted windows made the total **28.16 MiB higher**. Linux can merge or ignore these requests. The timing trials below measure completion and bytes attributed to the server separately.

### Do the forecasts reduce latency?

We ran a four-way comparison on the original GPT-OSS 20B file. **Layer** reads the selected weights for the current layer. **Meta** also requests the router data early. **Observe** adds next-layer prediction to Meta. **Issue** also sends the predicted reads. All use three workers on the same AMD EPYC 9V74 Linux VM, with AVX-512 VNNI and no GPU layers.

Each prompt had four rounds. We rotated the launch order so every method ran once in each position. Each fresh server handled two uncached requests for eight tokens. The cold launches began with zero GGUF pages resident. The last row leaves the filesystem cache intact. All token hashes matched for each input.

Times in seconds include startup through the end of the first request. The last two columns compare Issue with Layer for time to the first token and for the whole eight-token request. Ratios above one favor Issue. They are medians of within-round ratios, with wins in parentheses.

| Prompt | Layer | Meta | Observe | Issue | First token | Finish |
|---|---:|---:|---:|---:|---:|---:|
| [The](read-ahead/router-tiny.json) | 2.977 | 3.192 | 2.808 | 2.717 | 1.260× (3/4) | 1.072× (3/4) |
| [Short question](read-ahead/router-short.json) | 5.308 | 3.524 | 3.828 | 4.779 | 0.874× (2/4) | 1.070× (3/4) |
| [Code](read-ahead/router-code.json) | 4.305 | 4.522 | 3.763 | 4.459 | 0.984× (2/4) | 0.970× (2/4) |
| [Short, cache retained](read-ahead/router-warm.json) | 2.143 | 2.081 | 2.252 | 1.944 | 1.046× (2/4) | 1.103× (3/4) |

The next table separates time in the first request, after startup, from a second request to the same server. The final two columns show the medians of Linux process reads through the first completion. These counters include startup and the server executable. They cannot identify physical device traffic.

| Prompt | First vs Meta | First vs Observe | Repeat vs Layer | Layer GiB | Issue GiB |
|---|---:|---:|---:|---:|---:|
| The | 1.088× (3/4) | 1.056× (4/4) | 1.017× (2/4) | 4.990 | 4.977 |
| Short question | 0.928× (2/4) | 0.893× (1/4) | 1.066× (3/4) | 7.097 | 7.083 |
| Code | 0.916× (1/4) | 0.896× (0/4) | 0.938× (1/4) | 8.360 | 8.339 |
| Short, cache retained | 1.030× (3/4) | 1.147× (3/4) | 1.066× (3/4) | 0.000 | 0.000 |

**Predictions were accurate, but the speed gain depended on the comparison.** Across the 12 cold first requests, Issue proposed 1,862 windows. Of those, 1,810 (97.2%) were needed and 1,804 were fully resident in time. Against Layer, the median paired speedup for startup through completion was **1.037×** (8/12 wins). Against Observe it was **0.932×** (4/12). The repeat against Layer split 6/12 at 1.005×.

For the first request alone, after startup, Issue and Meta split 6/12 at 1.002×. Time from the first token to the last favored Issue in only 3/12 comparisons with Meta, with a median ratio of 0.966×. The median within-round change in process reads through completion was +2.0 MiB against Meta and −14.4 MiB against Layer. Accurate page predictions alone do not justify enabling this policy by default. Four rotations per prompt leave substantial uncertainty about small differences.

The cache-retained control illustrates that uncertainty. At most three of 2,956,438 pages were missing at launch. The layer, metadata and prediction counters all reported zero bytes advised, yet the paired launch ratio was 1.103×. That difference cannot be credited to prefetching.

### Balancing all six launch orders

In the four-way study, Issue ran before Layer in three of four rounds per prompt. A [follow-up with the same server](read-ahead/rotation/README.md) tested every order of Layer, Meta and Issue once per prompt. Each arm ran before each other arm in three of six rounds. All 54 servers began with zero GGUF pages resident and all 108 output ID hashes matched.

Against Meta, Issue’s median paired launch-to-finish ratio was **0.924× (6/18)**. The first request alone gave **0.907× (6/18)**. Against Layer the corresponding ratios were 1.055× (10/18) and 0.995× (9/18). Issue beat Layer through completion in all six rounds on “The”, two on the short question and two on code. The combined change still depends on the prompt. This experiment leaves out Observe, so the Meta comparison includes both prediction work and the resulting advice. The controls remain opt-in. [All paired measurements](read-ahead/rotation/pairs.csv) include losses.

### Rechecking a pending expert read

A [separate experiment](read-ahead/tail38/README.md) asked whether the original page check missed useful work. When its sample was mostly resident, we rechecked the last full 2 MiB window of a selected down projection that had needed a demand hint. If half or more of those pages were still missing, the reader could try the existing next-layer forecast. Both settings used the same experimental binary and the same prediction budget.

Across 18 cold pairs, the second check accounted for 610 predictions. The next layer needed 580 of them, and all 580 were ready. Total ready windows rose from 2,728 to 3,291. **Launch through completion was faster in only 7 of 18 pairs**, with a median paired ratio of 0.924×. The first request after startup split 9/18 at 0.998×. The interval from the first token to completion improved to 1.018× (11/18), and the repeat took longer at 0.981× (7/18). Setup varied substantially before the extra check could run. This trial gave no clear reason to ship a second trigger.

All 96 fixed-length responses matched their reference ID hashes, including the separate no-drop control. All six configurations in both cold score checks matched the complete FP32 references. The [individual pairs](read-ahead/tail38/pairs.csv) include every loss.

### Reading the output matrix during vocabulary setup

In a [separate experiment](read-ahead/projection/README.md), we asked the OS to read Granite’s 39.38 MiB output matrix before or after vocabulary setup. Starting early beat the later request in only one of six mapped pairs and two of six layer-reader pairs. All three policies, including no extra hint, matched the same scores. The [36-launch comparison](read-ahead/projection/findings.md) shows the effect of launch order.

### Checking the reader

All **91,696,128 vocabulary scores** on the [456-position input](read-ahead/oss-full.json) matched the [independent unmodified backend](avx512/gpt-oss-20b-layouts.json) on its original GGUF layout. The file was warm. A [cold check](read-ahead/oss-active.json) matched all **3,217,408 scores** after a one-token prefix over 16 singleton steps. The layer reader submitted 5.69 GiB of hints during that check. Both tests compare input and top-token hashes as well as the complete FP32 stream. The timings used an earlier development binary. Each record includes its executable digest.

### Reproduce on Linux

Use the pinned GPT-OSS download. Close other servers using this GGUF before `--drop-gguf`. The [benchmark](../../scripts/bench_gguf_reads.py) verifies file size, SHA-256, owner, link count and identity before advising away its pages. Only that GGUF is affected. The file lock is advisory. Omit the drop option to keep pages in cache.

```sh
python3 scripts/fetch_desktop.py gpt-oss-20b
taskset -c 0,2,4 python3 scripts/bench_gguf_reads.py --threads 3 --scores full --out local-runs/oss-full.json
taskset -c 0,2,4 python3 scripts/bench_gguf_reads.py --threads 3 --scores decode --steps 16 --drop-gguf --out local-runs/oss-active.json
for prompt in tiny short code; do
    taskset -c 0,2,4 python3 scripts/bench_gguf_reads.py --threads 3 --mask 0x15 \
        --prompt "$prompt" --steps 8 --rounds 6 --drop-gguf --out "local-runs/oss-repeat-$prompt.json"
done
taskset -c 0,2,4 python3 scripts/bench_gguf_reads.py --threads 3 --mask 0x15 \
    --prompt short --steps 8 --rounds 3 --out local-runs/oss-warm-short.json
```

### Reproducing the next-layer tests

For a real request on Linux, use the original GPT-OSS GGUF with at least two workers. These experimental options are off by default.

~~~sh
LLMCPU_RAW_DEMAND=1 LLMCPU_RAW_META=1 LLMCPU_RAW_NEXT=issue \
  python3 scripts/local.py gpt-oss-20b "What is a CPU cache?" \
    --weights stream-gguf --threads 3 --ctx 2048 --steps 128
~~~

Leave out `LLMCPU_RAW_NEXT` to prioritize just the router data. Change `issue` to `observe` to count predictions without sending them. To reproduce the comparisons, use a Linux build with AVX-512 VNNI, close other readers and adjust both CPU masks for the machine. The cold commands evict the verified model file before each arm. Each output needs a new name.

~~~bash
bench=(taskset -c 0,2,4 python3 scripts/bench_gguf_reads.py --threads 3)
plan=(--route-metadata --next-plane both)
"${bench[@]}" --next-plane observe --scores decode --steps 16 --drop-gguf \
    --out local-runs/router-audit.json
"${bench[@]}" "${plan[@]}" --scores decode --steps 16 --drop-gguf \
    --out local-runs/router-decode.json
"${bench[@]}" "${plan[@]}" --scores full --out local-runs/router-full.json
"${bench[@]}" "${plan[@]}" --scores full --drop-gguf \
    --out local-runs/router-dropfull.json
for p in tiny short code; do
    "${bench[@]}" "${plan[@]}" --mask 0x15 --prompt "$p" --steps 8 --rounds 4 \
        --drop-gguf --out "local-runs/router-$p.json"
done
"${bench[@]}" "${plan[@]}" --mask 0x15 --prompt short --steps 8 --rounds 4 \
    --out local-runs/router-warm.json
~~~

The checker compares the full 456-position or 16-step score hashes against the archived reference. The server benchmark verifies output IDs, estimated expert volume, 24 layers and all 72 projections per graph. It rejects a cold Issue trial that never sent predictive advice. The number of chosen experts and their total bytes cannot establish that two routing traces had identical expert IDs.
