# Eight independent CPU requests per model

This experiment lets one CPU server process up to eight independent continuations in a single graph. The [pilot patch](pilot.patch) adds two opt-in policies. The normal four-slot setting stays unchanged. We tested Qwen3 0.6B Q8_0 and Granite 3.0 1B A400M Q4_K_M.

The [follow-up build](release/README.md) drops the pilot's four-row cap control and keeps a single opt-in eight-slot policy. Each parallel policy matched the [solo scores](release/summary.md) across 2,192 positions, including repeated runs with AVX2. With natural stops, eight slots took fewer model calls than four on Qwen3 (59 versus 63) and more on Granite (65 versus 58). Some completed requests left gaps between active slots. The call count alone does not measure time saved.

The [fragmented-slot study](gaps/README.md) tests what happens when requests finish and leave gaps. With slots 0, 2 and 5 active, the original policy needs three model calls. The indexed version can process them together while reading each sequence's keys and values in their original order. In the [627-position checks](gaps/study/summary.md), the revised indexed version used 273 calls instead of 506 on Granite and 279 instead of 503 on Qwen3. All 126,084,057 scores per policy matched one-slot inference across both models. These counts include prompts and reset checks. They do not measure wall time.

On [32 questions with natural stopping](gaps/natural/summary.md), indexing reduced the number of calls from 131 to 85 on Qwen3 and from 114 to 83 on Granite. Each model finished 14 answers at EOS and 18 at the output limit. The [separate AVX2 check](gaps/study/summary.md) also matched all scores on the 627-position test, with 276 calls on Qwen3 and 275 on Granite.

Two [chat queues](release/summary.md#whole-command-checks) and two [plain-text queues](raw-commands/summary.md) checked the actual client from process start to exit. Within each model, one, four and eight slots emitted identical JSON Lines. The 24 plain-text requests included 11 repeated inputs and mixed-language text. The 11 chat requests per model included early stops.

On the follow-up build, [six rotations through all launch orders](release/summary.md) ran the same 16 short requests with a fixed total of 184 generated IDs. Eight slots beat four on both models in every rotation. The three CPU workers shared one repacked model. The following table reports medians. The gain is the median of the within-rotation ratios, so it can differ from the ratio of median times.

| Model | Four slots | Eight slots | Paired gain | Median first token at four | Median first token at eight |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 4.00 s | 3.53 s | 1.108× | 259 ms | 494 ms |
| Granite | 2.99 s | 2.54 s | 1.167× | 199 ms | 314 ms |

These queues forced each answer to its token limit. Individual requests waited longer for an answer. The evidence supports an optional setting for throughput on this workload. The regular client defaults to four slots.

### Four slots with gaps

The [four-slot extension](gaps/four/README.md) also groups active requests when an intervening slot becomes free. In the [repacked checks](gaps/four/study/summary.md) with 512 positions per slot, Qwen3 used 220 calls instead of 267 and Granite used 217 instead of 273. Both models matched the one-slot output scores at both cache sizes. The check covers all 15 nonempty subsets of four slots. At position 256 the server returned to single-row execution to preserve the original reduction order.

With mapped weights and 512 positions, the same test reduced calls from 269 to 218 on Qwen3 and from 271 to 215 on Granite. Compare results within one weight layout. [Changing the layout alone](gaps/four/study/compare/README.md) changed 6 of 49 one-slot replies on Granite and none on Qwen3. The comparison stops at the first different token in each reply so both sides always have the same input history.

## Controls

| Name | Slots | Maximum rows | Purpose |
| --- | ---: | ---: | ---: |
| solo | 1 | 1 | Single-user reference |
| exact | 4 | 4 | Existing ordered policy |
| cap4 | 8 | 4 | Eight active clients with four-row arithmetic |
| pool8 | 8 | 8 | Eight active clients with wider graphs |

The two new settings use an explicit `LLMCPU_SLOT_POLICY` value. They require eight separate 256-position contexts with FP16 flash attention and the existing CPU and worker constraints. Each prompt stays in one call. Only adjacent slot IDs can share a one-token continuation graph. The server keeps the original key, value and mask ownership for each slot and applies the same quantized and FP32 projection ordering as the four-slot policy.

## End-to-end queue throughput

Rates are median delivered IDs per second. Each gain is the median of paired control queue times divided by the corresponding pool8 time. Counts in parentheses give faster rounds out of all rounds. Values below 1× mean the wider queue took longer.

| Timing file | solo | exact | cap4 | pool8 | Vs solo | Vs exact | Vs cap4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [time-granite](raw/slots8-time-granite.json) | 51.54 | 66.27 | 69.27 | 77.33 | 1.544× (4/4) | 1.154× (4/4) | 1.165× (4/4) |
| [time-q3](raw/slots8-time-q3.json) | 35.08 | 53.37 | 57.59 | 60.87 | 1.761× (4/4) | 1.187× (4/4) | 1.062× (3/4) |

## Latency in seconds

Each cell goes from four-slot exact to pool8. Queue time runs from the initial release barrier to the final completed response. Time to first ID and request latency start at individual submission. Queue completion starts at the common barrier. The first three columns use medians and the last uses nearest-rank p95.

| Timing file | Queue | First ID | Request latency | Queue completion p95 |
| --- | ---: | ---: | ---: | ---: |
| [time-granite](raw/slots8-time-granite.json) | 2.778 → 2.386 | 0.163 → 0.284 | 0.692 → 1.165 | 3.112 → 2.725 |
| [time-q3](raw/slots8-time-q3.json) | 3.450 → 3.025 | 0.241 → 0.369 | 0.831 → 1.448 | 3.530 → 3.125 |

## Actual work

The server emits a one-time trace when it accepts an ordered eight-row graph. The marker column counts timed pool8 rounds that reported it. Calls and active refills are medians for exact and pool8. A refill means a new user on a previously occupied slot received a token while another user continued generating.

| Timing file | Score proof | Eight-row marker | Calls | Active refills |
| --- | ---: | ---: | ---: | ---: |
| [time-granite](raw/slots8-time-granite.json) | [granite](raw/slots8-granite.json) | 4/4 | 82 → 52 | 12 → 8 |
| [time-q3](raw/slots8-time-q3.json) | [q3](raw/slots8-q3.json) | 4/4 | 78.5 → 51.5 | 12 → 8 |

Every timed trial checks delivered token IDs against its one-user reference and the paired score workload. The two runs can group requests differently as clients finish. Only score runs hash full vectors. All four policies share the same requests in each rotation. A block of four rotations balances the execution positions and every directed pair of consecutive policies. The measurements include prompt evaluation, generation, slot refill and loopback delivery. Startup, tokenization, warmup and reset checks are excluded.

## Numerical evidence

Across all score reports, pool8 matched the one-user output at **1,636 positions** and **149,075,288 FP32 vocabulary scores**. The counts include repeated settings. The four-slot and capped controls also matched the same reference within each run. Each SHA-256 covers a complete FP32 row before sampling. The checker verifies stream ownership, position, vocabulary width and projection order. The table counts only requests in each workload.

| Score file | Model | Dispatch | IDs | FP32 scores | Widths above four | IDs in wide graphs | Eight-row calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [avx2-granite](raw/slots8-avx2-granite.json) | granite-moe | AVX2 controls | 184 | 9,044,520 | 5, 6, 8 | 137 | 13 |
| [avx2-q3](raw/slots8-avx2-q3.json) | qwen3-0.6b | AVX2 controls | 184 | 27,956,224 | 5, 6, 7, 8 | 143 | 14 |
| [avx2-widths-granite](raw/slots8-avx2-widths-granite.json) | granite-moe | AVX2 controls | 300 | 14,746,500 | 5, 6, 7, 8 | 199 | 7 |
| [granite](raw/slots8-granite.json) | granite-moe | AVX-512 VNNI | 184 | 9,044,520 | 5, 6, 7, 8 | 137 | 14 |
| [q3](raw/slots8-q3.json) | qwen3-0.6b | AVX-512 VNNI | 184 | 27,956,224 | 6, 7, 8 | 138 | 14 |
| [widths-granite](raw/slots8-widths-granite.json) | granite-moe | AVX-512 VNNI | 300 | 14,746,500 | 5, 6, 7, 8 | 214 | 6 |
| [widths-q3](raw/slots8-widths-q3.json) | qwen3-0.6b | AVX-512 VNNI | 300 | 45,580,800 | 5, 6, 7, 8 | 203 | 7 |

The following call counts include prompt evaluation and exclude warmup and reset probes. Active reuse counts a new prompt in a previously used slot while another user still had a live generation in the server trace. For timings the client also checks actual response timestamps. Fewer calls alone do not establish a speedup.

| Score file | Scenario | Prompt IDs | solo calls | exact calls | cap4 calls | pool8 calls | Active reuse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [avx2-granite](raw/slots8-avx2-granite.json) | queue | 546 | 184 | 71 | 67 | 50 | 8 |
| [avx2-q3](raw/slots8-avx2-q3.json) | queue | 499 | 184 | 71 | 66 | 48 | 8 |
| [avx2-widths-granite](raw/slots8-avx2-widths-granite.json) | widths | 749 | 300 | 134 | 134 | 107 | 15 |
| [granite](raw/slots8-granite.json) | queue | 546 | 184 | 74 | 67 | 49 | 8 |
| [q3](raw/slots8-q3.json) | queue | 499 | 184 | 70 | 66 | 51 | 8 |
| [widths-granite](raw/slots8-widths-granite.json) | widths | 749 | 300 | 133 | 134 | 102 | 15 |
| [widths-q3](raw/slots8-widths-q3.json) | widths | 683 | 300 | 133 | 138 | 101 | 15 |

| Model | Layout | Worker mask | Dispatch control | Verified wide shapes |
| --- | ---: | ---: | ---: | ---: |
| granite-moe | repack | 0x15 | Automatic | 5, 6, 7, 8 |
| granite-moe | repack | 0x15 | AVX2 | 5, 6, 7, 8 |
| qwen3-0.6b | repack | 0x15 | Automatic | 5, 6, 7, 8 |
| qwen3-0.6b | repack | 0x15 | AVX2 | 5, 6, 7, 8 |

The steady queue immediately refills free slots. The optional widths diagnostic launches waves of 8, 7, 6 and 5 requests to cover infrequent shapes. Its rate is excluded. No score or timing claim is made for a different checkpoint, CPU, weight layout or worker configuration. Software AVX2 controls run on the same host.

## Workload and reproduction

| Scenario | Requests | Base output length | Weights | Worker mask | Logical CPUs |
| --- | ---: | ---: | ---: | ---: | ---: |
| queue | 16 | 8 | repack | 0x15 | 0, 2, 4 |
| widths | 26 | 8 | repack | 0x15 | 0, 2, 4 |

The test uses distinct public prompts and fixed greedy output lengths, with EOS suppressed for equal work. Each arm checks eight warmup prompts and eight reset prompts separately. Different layouts can [change the result](../../weight-layouts.md), so all comparisons use identical weights and settings.

The [manifest](raw-map.json) contains the raw report hashes and replay arguments. The [source identities](source.json) include the local Git base and tree, plus hashes of the five files before and after the patch. Only the empty context lines lose their leading space in the published patch. The validator restores those markers when checking the original Git diff digest. Check the [executable digests](raw/binaries.sha256), [version](raw/version.txt) and [window fixture](raw/window.txt). The runtime uses b13171 with the Linux CPU backend and zero GPU layers. The [public HTTP helper](../../../../tests/slot_replay.py) provides the original sampler, cache checks and loopback client.

Check the archived evidence from this directory without a model.

```bash
python3 -BS validate.py
python3 -BS fixtures.py
python3 -BS test_validate.py
```

The pilot targets the historical source at `2a47b35136101da3f425deab58ee32dc408d6411f7b9d688bed0c210dfbb57bd`. Use a separate checkout of that revision with the pinned [b13171 dependency](../../../../DESKTOP.md). Copy this entire report directory into `results/desktop/batching/eight` in that checkout before running these commands from its root. Later revisions may have different slot policies and patch contexts.

```bash
D=results/desktop/batching/eight
python3 -BS "$D/validate.py" --check-source .
git apply --check "$D/pilot.patch"
git apply "$D/pilot.patch"
python3 -BS "$D/validate.py" --check-patched .
cmake -S src/desktop -B build/eight-local -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/eight-local --target llama-server
c++ -std=c++17 tests/slot_windows.cpp -o build/eight-local/check-slot-windows
build/eight-local/check-slot-windows
```

Use the [replay arguments](raw-map.json) from this directory, replacing `$SERVER` with the new absolute server path and `$OUT` with a fresh local directory. Run score commands before the paired timings. Select CPU IDs available on the test host for both halves. Pass the resulting JSON files to `python3 -BS audit.py` for an offline check of your own build. New runs compare their own binary hashes, prompts, outputs and settings.
