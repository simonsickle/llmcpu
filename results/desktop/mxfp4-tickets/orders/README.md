# Why two-token verification changed GPT-OSS scores

**On this GPT-OSS 20B history, the FP32 router path explains the difference.** Enabling only the ordered FP32 bit reproduced every singleton score and every grouped expert count. Enabling the other three bits together reproduced ordinary two-token inference. Disabling the custom FP32 implementation while keeping the FP32 bit set also restored the ordinary result.

These six correctness checks used the same [mapped GPT-OSS 20B GGUF](../routes/database.json), the same Linux checker and the same three CPU workers pinned to guest CPUs 0, 2 and 4 on an AMD EPYC 9V74. They explain the [earlier route comparison](../routes/README.md). The general ordered verification setting remains `LLMCPU_STABLE=15`. The single-bit intervention only covers the measured prompt and continuation, with two inputs per verification call.

| Run | `LLMCPU_STABLE` | Intervention | Reproduced |
| --- | ---: | --- | --- |
| [FP32](raw/f32.json) | 2 | Only ordered FP32 products | Singleton |
| [Other bits](raw/without-f32.json) | 13 | All ordered paths except FP32 | Ordinary pairs |
| [Quantized](raw/quant.json) | 1 | Quantized and tiled products | Ordinary pairs |
| [BF16](raw/bf16.json) | 4 | BF16 products | Ordinary pairs |
| [Attention](raw/attention.json) | 8 | Attention order | Ordinary pairs |
| [FP32 implementation disabled](raw/f32-disabled.json) | 2 | Add `LLMCPU_NO_F32=1` | Ordinary pairs |

The [full tables](tables.md) compare each setting with both controls. A match requires the same 64 top IDs, SHA-256 digests of all 64 complete FP32 score rows and identical per-expert counts at each of 24 layers for each of 32 input pairs. Each run covers 12,869,632 continuation scores and 2,376 expert projection events, including the prefix. All six prefix count arrays matched. The prefix contributes route counts only. These checks do not measure speed.

## What changed first

After a 32-token prefix, the checker consumed the same 64 published greedy IDs in disjoint input pairs. The first changed score hash was at continuation input 2, absolute position 34. The first change in measured expert counts came later, at inputs 8–9, absolute positions 40–41, in layer 17. Compared with ordered pairs, ordinary pairs selected expert 14 once instead of zero times, and expert 21 once instead of twice.

Ordinary grouping changed 62 score vectors and 53 of the 768 sets of expert counts. The top ID changed from 1,131 to 69,974 after input 25, and from 279 to 793 after input 27. Each replay still consumed the same recorded history. Input 63 predicts one token beyond the recorded reply. All indices are zero-based. These observations cannot localize the first change in a hidden value. Per-expert counts cannot tell which input used an unshared expert.

## Why the router matters

The [GGUF inventory](inventory.json) identifies all 459 tensors in the measured file. The 24 router weights are the only rank-two FP32 tensors whose names end in `.weight`. They each have shape 2,880 × 32. There are also 72 FP32 expert bias tables of exactly the same shape, so shape alone cannot identify a router.

| Tensor role | Type | Count |
| --- | --- | ---: |
| Router matrices | F32 | 24 |
| Expert bias tables | F32 | 72 |
| Other vectors, including norms and biases | F32 | 193 |
| Attention matrices, token table and language head | Q8_0 | 98 |
| Expert weights | MXFP4 | 72 |

The [pinned model graph](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/models/openai-moe.cpp) sends each router matrix to the mixture-of-experts branch. In the [graph builder](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/llama-graph.cpp#L2441), router logits affect both the four selected indices and the [softmax weights](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/llama-graph.cpp#L2545) in the [expert sum](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/llama-graph.cpp#L2791). A rounded weight can change an output even while the four indices are unchanged. Expert bias tables enter indexed additions.

At the [tested revision](../routes/link.json), the [CPU hook](../../../../src/desktop/CMakeLists.txt) admits ordered FP32 matrix multiplication under bit 2. The [matrix dispatcher](../../../../src/desktop/matrix.cpp) selects `llmcpu_verify_f32_pair` for eligible two-input FP32 products. The [assembly](../../../../src/desktop/kquants.S) keeps four independent sums per input and uses the same final reduction as the single-input path. Every probe required the exact requested order marker and the MXFP4 and Q8_0 AVX-512 VNNI markers. The F32 AVX2-FMA availability marker disappeared only with `LLMCPU_NO_F32=1`. This marker reports availability. The identification of the router uses the matched control, graph and tensor inventory. No per-call assembly counter was collected.

The loaded sliding window was 128 tokens, longer than all 96 positions. The separate attention intervention did not reproduce the singleton result. This workload does not test sliding-window eviction or long-context partitioning.

## Verification without a model

Run in the current checkout with Python 3.11 or newer.

~~~bash
O="$PWD/results/desktop/mxfp4-tickets/orders"
(cd "$O" && sha256sum -c SHA256SUMS)
python3 -BS "$O/../routes/archive.py"
python3 -BS "$O/guard.py" --table "$O/tables.md"
python3 -BS "$O/inventory.py"
python3 -BS "$O/test_protocol.py"
python3 -BS "$O/test_inventory.py"
~~~

The [route archive check](../routes/archive.py) verifies the binary and source identities in [link.json](../routes/link.json), including the original 2,906-byte prefix of the ordinary two-input capture helper. The six additional probes used the full [helper](../routes/pair_diff.py) pinned in [protocol.py](protocol.py). Their raw records also identify the launcher and protocol by digest. The same checker binary was used for both two-input controls and the six interventions.

The [guard](guard.py) verifies pinned controls, launch settings, binary identity, affinity, marker counts and every recorded row and route. It also requires the same two outcomes for the six settings. The [table generator](analyze.py) can describe a new outcome without requiring this split. The [runner](run.py) hashes the complete GGUF once, checks the same file and executable identities between subprocesses, locks the model against other cooperating launches, and refuses to overwrite results. Each report retains per-row digests and the digest of all score bytes. The original float arrays are unavailable offline. A mismatch identifies a differing row but gives no bound on the size of the change.

The [metadata reader](inventory.py) checks a 24-byte GGUF header and the 27,906-byte tensor directory at the measured offset. It expands the 22 recorded classes into all 459 names, shapes, type codes and byte offsets, regenerates the exact directory SHA-256 and independently calculates the 12,109,566,624-byte file extent. The full GGUF hash is taken from the [verified singleton control](../routes/database.json) and confirmed during the six-run collection. The metadata-only check does not rehash model payloads.

## Fresh runs

Follow the [Linux replay recipe](../routes/README.md#replay-on-linux) to build the checker and set `MODEL`, `P`, `R` and `WORK`. Run these commands from the checkout containing the published evidence and keep the original three CPU IDs if available. For a rebuild, `--rebuilt` allows a different executable hash and three-CPU affinity. It preserves the pinned history, model digest and numerical checks. The comparisons use the archived controls even when the new binary differs. New reports are stored outside this archive.

~~~bash
set -eu
O="$P/orders"
out="$WORK/fresh-orders"
python3 -BS "$O/inventory.py" --model "$MODEL"
taskset -c 0,2,4 python3 -BuS "$O/run.py" --checker "$R/check-pairs" \
    --model "$MODEL" --out "$out" --rebuilt
python3 -BS "$O/analyze.py" --raw "$out" --rebuilt
python3 -BS "$O/guard.py" --raw "$out" --rebuilt
~~~

For an initial two-run diagnostic, append `--only f32 without-f32` to the launch and analysis commands. Use the remaining names on a subsequent launch into the same directory to finish the six-run check.
