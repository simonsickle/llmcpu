# Does the CPU worker count change the next token?

A three-worker CPU pool changed two recorded greedy answers relative to four workers. The divergence appeared with the same model file and both the bundled stock operators and the accelerated CPU operators. Keeping the attention split count at four restored every recorded score digest in the fixed trials, including with only three workers. These checks concern reproducibility. They do not show a universal speedup.

## Verify the evidence offline

Use Python 3.11 or newer. No GGUF, native binary, third-party packages or network are required.

```sh
python3 -BS audit.py --complete
python3 -BS test_audit.py -v
```

The default run verifies the [record checksums](records/SHA256SUMS), pinned binary and model identities, guest settings, request coverage, full FP32 row hashes, original worker-search digests and the synthetic controls. Add `--json` for machine-readable results. Pass one or more JSON filenames for independent checks of new recordings. The latter mode accepts new executable hashes and incomplete sets of experiments. Use `--complete` to also require full SmolLM2, Granite and Qwen3 trials, their four-round timing controls and the SmolLM2 boundary sweep from the recorded builds.

## What changed

For a prompt of length *n*, output index *i* uses the vocabulary row at position *n − 1 + i*. Both coordinates start at zero. The first output is sampled from the final prompt row. All later outputs need a new single-token decode. Once position 256 is reached, the KV extent can round up to 512. The b13171 CPU attention implementation may divide that extent into a different number of chunks when the worker count changes. Merging the partial sums in floating point can change some scores and occasionally the winning token.

| Model and prompt | First changed FP32 position | First changed greedy ID | Differing rows before histories diverged |
| --- | ---: | --- | ---: |
| [SmolLM2 135M, 248 inputs](records/parts46-full_smollm2-135m.json) | 258 | 788 → 49 at position 261 | 4 |
| [Granite 1B A400M, 248 inputs](records/parts46-full_granite-moe.json) | 256 | All 16 IDs matched | 7 |
| [Granite 1B A400M, 509 inputs](records/parts46-full_granite-moe.json) | 509 | 32 → 203 at position 519 | 11 |
| [Qwen3 0.6B, 248 inputs](records/parts46-full_qwen3-0.6b.json) | 258 | All 16 IDs matched | 5 |
| [Qwen3 0.6B, 509 inputs](records/parts46-full_qwen3-0.6b.json) | 509 | All 16 IDs matched | 15 |

Across the three full replays, each original three-worker control differed from the four-worker baseline on 47 of the 66 eligible late rows. Of these rows, 42 still had an identical input history. All three fixed configurations matched every row on all three models. Including the probes, this covers 504 complete vocabulary vectors containing 42,040,824 FP32 values. The totals include repeated requests and comparisons of the same inputs under multiple configurations.

The ID pairs point from four to three workers. Compare the [pre-change SmolLM2 control](records/parts46-control_smollm2-135m.json) and [focused candidate replay](records/parts46-change_smollm2-135m.json). At 248 inputs both builds reproduced the same baseline row hashes and token sequence digests across ten corresponding controls. SmolLM2's first changed vector occurred at output index 11. The greedy winner changed at output index 14. Row 15 used a different input history, so attributing that row's difference solely to attention rounding would overstate the evidence.

The repository's worker tuner made three complete rounds at 32, 248 and 509 input IDs, with 16 requested output IDs apiece. It retained four unpinned workers for [SmolLM2](records/worker45-initial_smollm2-135m.json), [Granite](records/worker45-initial_granite-moe.json) and [Qwen3](records/worker45-initial_qwen3-0.6b.json). The records disqualified the changed IDs. The ordinary Qwen3 search preserved IDs, which alone cannot establish identical logit vectors. The worker search's own speed and qualification formulas can be audited separately from a repository checkout with `python3 -BS scripts/audit_tune_workers.py --same-binary /path/to/kv_split/records/worker45-*.json`.

## Crossing the attention boundary

The [SmolLM2 sweep](records/parts46-cross_smollm2-135m.json) varied the input length while requesting 16 output IDs. With 241 input tokens, the final score position was 255. With 242 inputs, the last position reached 256. Neither case changed any scores. At 248, 255, 256 and 257 inputs, the first differing positions were 258, 257, 259 and 259 respectively. The winner changed at 261, 269 and 267 for the 248-, 256- and 257-token inputs. At 509 inputs, all scores agreed again.

Each of the three fixed configurations matched all 120 vocabulary rows including probes, or 5,898,240 FP32 values per configuration. This sweep overlaps the earlier 248- and 509-token tests.

## Controls and limits

- The original Linux guest allowed CPUs 0–4, exposed three L2 sharing domains, and had a four-CPU cgroup quota. A mask restricts the whole worker pool. The records show which CPUs were allowed. Physical core placement was unknown.
- Each unmodified CPU and same-binary stock control runs four and three unrestricted workers, three workers on CPUs 0, 2, 4, four on 0, 1, 2, 4 and a split pool. The split pool uses three workers for generation and four for prompts of at least 128 tokens. The stock controls retain mapped weights and disable accelerated operators and the fast greedy sampler.
- The candidate adds three runs with `LLMCPU_KV_PARTS=4` on three unrestricted workers, three masked workers and the split pool. Each must produce exactly one `llmcpu KV parts 4 workers 3` activation marker and no scratch decline. A marker proves some eligible work executed. The independent output checks cover every generated row, including fallbacks.
- Every run is single-slot, uncached, context 1,024 and fixed-length greedy. The probes before and after the test both use 32 inputs and four outputs. A full three-case run checks 56 FP32 vocabulary rows per arm. Original worker-search and replay records are linked through input and output SHA-256 hashes.
- The server hashes every full FP32 vocabulary array before sampling. The live runner checks streamed IDs against server delivery lines. The archive omits token sequences, source weights and logit values. An offline reader can recompute which score hashes differ, verify output-digest equality and check the consistency of recorded first-token metadata. It cannot recover the exact token IDs or logit magnitudes from a digest. The manifest detects file changes and does not authenticate an external signer.

## Synthetic attention graphs

The [default dispatch](records/graph.json) and [AVX-512 and VNNI disabled](records/graph2.json) traces use the same binary. Each records five original worker counts, ten requested worker/partition pairs, six malformed or out-of-range settings and one stock control with the override present. Both dispatch settings produced identical recorded hashes.

Nine graphs cover head widths 64 and 128, split and unsplit lengths from 256 to 2,048, odd lengths 513 and 1,041, separate and interleaved cache layouts and four mask lengths. Each launch returns 47,872 FP32 values. The original three- and four-worker outputs differed at 31,688 entries. Every requested split count matched its original target worker count byte for byte. All invalid settings and the stock control retained the original three-worker digest. The live graph helper compares bytes, while the offline audit checks hashes, reported counts, inverse symmetry, valid trace markers and coverage.

## Reproduce on the original Linux layout

Use a separate copy of llmcpu at `2a47b35` with the pinned llama.cpp b13171 dependency and local copies of the public GGUFs. This revision contains the [worker tuner](../../../../scripts/tune_workers.py) used by the replay scripts. Its native source matches the original build at `2d1e37e`. The [candidate patch](fixed_kv.patch) contains the optional attention code, its include point, graph fixture and build target. The distributed runtime keeps its normal partition count.

```sh
# Run in the llmcpu checkout. Save the unmodified server separately first.
k=/absolute/path/to/kv_split
cmake -S src/desktop -B build/kv-control -DCMAKE_BUILD_TYPE=Release
cmake --build build/kv-control --target llama-server
cp build/kv-control/bin/llama-server build/kv-original
patch -p1 < "$k/fixed_kv.patch"
cmake -S src/desktop -B build/kv-candidate -DCMAKE_BUILD_TYPE=Release
cmake --build build/kv-candidate --target llama-server check-fixed-kv

server=build/kv-candidate/bin/llama-server
graph=build/kv-candidate/bin/check-fixed-kv
taskset -c 0,2,4 python3 -BS "$k/graph_proof.py" "$graph" --out graph.json
taskset -c 0,2,4 python3 -BS "$k/graph_proof.py" "$graph" --avx2 --out graph-avx2.json
taskset -c 0-4 python3 -BS "$k/replay.py" smollm2-135m --binary build/kv-original \
  --lengths 32 248 509 --out control.json
taskset -c 0-4 python3 -BS "$k/replay.py" smollm2-135m --binary "$server" \
  --parts 4 --lengths 32 248 509 --out fixed.json
python3 -BS "$k/audit.py" graph.json graph-avx2.json control.json fixed.json
```

Run each test separately. The guest-specific scripts refuse other topologies or quotas. Force a full link to the saved worker search with `--reference "$k/records/worker45-initial_smollm2-135m.json"` on both full replays. Use the corresponding alias and reference for the other models. The focused SmolLM2 replay uses `--lengths 248`. To test the boundary, use `--lengths 241 242 248 255 256 257 509` without a reference. With 16 requested outputs, inputs of 241 and 242 end at score positions 255 and 256.

## Measure cost independently

**The regular four-worker pool won every round on all three models** against both fixed three-worker alternatives. The table compares elapsed time for the two requests together. Each used 32 output tokens. Both alternatives keep four attention partitions during generation. The first uses four workers for long prompts and three for generation. The second uses three for both.

| Model | Log and code input lengths | Fixed split vs four workers | Fixed three vs four workers | Answers changed by the unmodified split |
|---|---:|---:|---:|---|
| [Granite 1B A400M](records/kvtiming47-granite-moe.json) | 568 and 433 | 0.869× | 0.779× | Both |
| [Qwen3 0.6B](records/kvtiming47-qwen3-0.6b.json) | 543 and 380 | 0.858× | 0.748× | Neither |
| [SmolLM2 135M](records/kvtiming47-smollm2-135m.json) | 568 and 435 | 0.805× | 0.736× | Log analysis |

Only Qwen3 kept both answers under the unmodified split. Holding worker counts constant there, the fixed partition count gave a combined ratio of 0.921× and lost all four rounds. The faster prompt pool did help relative to using three fixed workers throughout, with combined ratios of 1.168×, 1.196× and 1.076× on Granite, Qwen3 and SmolLM2 respectively.

The score audit adds substantial work. The separate timing runner rejects any score-hashing marker. It requires the same sampler and delivery checks, exact fixed-arm IDs and KV activation. Its two uncached workloads analyze a long slow-query log and rewrite a Python module. Both must reach 256 input IDs. The runner measures 32 or 64 generated IDs and uses 16 fresh server launches for four balanced rounds. Use an idle machine and keep each run's output path fresh.

```sh
taskset -c 0-4 python3 -BS "$k/timing.py" smollm2-135m --binary "$server" \
  --rounds 4 --steps 32 --out timed.json
python3 -BS "$k/audit.py" timed.json
LLMCPU_REPO=. python3 -BS "$k/test_runner.py" -v
```

Each paired ratio is the first duration divided by the second in the same round. Values above one favor the second setting. The combined ratio first sums the two prompts within each round. The report includes median ratios, median absolute deviations and win counts for wall time, prompt processing and generation. A changed answer in the unmodified three-worker split suppresses any affected ratio. The other three arms must agree for all prompts and probes.

| Report field | First setting | Second setting |
| --- | --- | --- |
| split_vs_default | Four unpinned | Fixed three plus four for prompts |
| single_vs_default | Four unpinned | Fixed three masked |
| split_cost | Original three plus four for prompts | Fixed three plus four for prompts |
| split_vs_single | Fixed three masked | Fixed three plus four for prompts |
| plain_vs_default | Four unpinned | Original three plus four for prompts |

Linux cgroup CPU usage and throttling counters cover the entire visible guest. They can include other processes. Throttled microseconds are cumulative and can exceed wall time. Timing data cannot establish full score parity. Test smaller pools with fixed attention splits when a representative workload suggests a benefit, and keep the tuner’s ordinary refusal to recommend changed answers.
