# Why Granite kept the original final layer

The first HTTP test predicted that every layer would fuse on the server. Both [two-worker](raw/pipe73-2-proof.log.gz) and [four-worker](raw/pipe73-4-proof.log.gz) runs rejected that prediction at the second event. The CPU server had reused space occupied by the input activation for the last layer's output. Its [overlap check](../native/README.md) correctly declined to combine those operations. These rejected runs provide no speed measurements.

## What the traces show

The workload used mapped Granite 3.0 1B A400M Instruct Q4_K_M with one 4,096-position slot. Every request started with an empty prompt cache. The five prompt and output lengths were 15×32, 15×32, 15×64, 509×32 and 128×32. The original pilot checked 22,414,680 scores per arm on a separate fixed graph before trying HTTP. That graph fused all 24 layers on the initial singleton. The server's allocation pattern was different.

The [observer](probe/observe.py.gz) reran the original pilot with its original server and retained the ordered events at the rejected check. Every sampled position has one input view, one digest of the 49,155 FP32 logits and one delivered ID. Those three records account for 576 events. The first predicted ID of each request comes from prompt processing. The remaining 187 positions used the fused path in layers 0 through 22. Those 4,301 fusions plus the two ordinary row markers on the first prompt give **4,879 total events**. The original assertion expected one last-layer fusion per output and no row markers, yielding 5,069 events.

| Workers | Recovered events | Q4_K fusions | Q6_K fusions | Last-layer overlaps | Delivered IDs checked |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | [4,879](raw/observed-2.trace.json.gz) | 2,244 | 2,057 | [192](raw/reasons-2.json.gz) | 192 |
| 4 | [4,879](raw/observed-4.trace.json.gz) | 2,244 | 2,057 | [192](raw/reasons-4.json.gz) | 192 |

The observer's output matches each corresponding historical mapped reference on every delivered ID and every full score digest, covering 9,437,760 FP32 values per worker count. The [two-worker](../../two/model/raw/rows257-scores-mapped.json) and [four-worker](../../four/model/raw/rows456-v2-scores-mapped.json) controls are independent of this probe. The earlier four-worker control used a different affinity policy. No timings are compared.

The [two-worker observer log](raw/explain2.log.gz) and [four-worker observer log](raw/explain4.log.gz) preserve the original rejection after recording the actual events. The pilot ended before its final control and continuation checks, so the recovered traces alone cannot replace a passing end-to-end proof.

## Isolating the overlap

A separate [diagnostic build](raw/link.log.gz) compiled a copy of the dispatch source. The [link driver](probe/link.py.gz) added worker-zero logging at the early returns and linked the replacement object before the CPU library. [The diagnostic replay](probe/diagnose.py.gz) required all 4,879 events to match the original server in order, including every delivered ID and score digest. Both replays [passed](raw/reasons.log.gz). The extra diagnostics were recorded separately.

The five bits at guard 81 indicate overlap of the down output with the input activation, selected IDs, gate weights, up weights and down weights, in that order. All 192 calls returned `10000`. Retaining the original barriers protects the activation until the workers finish reading it. The flags do not reveal how many bytes overlapped.

The 509-token prompt spans two microbatches. Its first 256 tokens have no requested output, accounting for one additional gate rejection at the shape check on line 56. After a rejected gate, the up and down nodes each fail the four-operation pattern at line 36. This gives 193 gate records, 193 up records and 193 down records. The raw line numbers refer to the uninstrumented [native patch](../native/release.patch.gz).

## Verify without models

From the llmcpu root with Python 3.11 or newer, run

~~~bash
d=results/desktop/granite-routing/pipeline/fallback
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/../native/verify.py"
python3 -BS "$d/audit.py"
python3 -BS "$d/test_audit.py"
~~~

The [manifest](manifest.json) identifies each gzip file and its uncompressed bytes. The verifier reconstructs the full event stream from the earlier per-position references, checks both rejection messages, and checks the diagnostic line order including the extra prompt microbatch. Removing the diagnostic print blocks must recover the native implementation byte for byte. The [original driver](live72/serve.py.gz), [original assumptions](live72/protocol.py.gz) and associated files remain frozen. Their original README describes the failed prediction.

## Reproduce the observation

Use a Linux x86-64 host with AVX-512 VNNI, CPUs 0, 1, 2 and 4 available, the archived mapped Granite GGUF under `models`, and the [native build prerequisites](../native/README.md). The unchanged pilot checks the independent b13171 executable at `build/upstream/bin/check-desktop-logits` against SHA-256 `c55f4edd203907fb8c3a310a4764e480faac8a2702c26674c517305adb9162c5`. Use two fresh directory names. The first command builds the patched server. Skip that step if the verified native build already exists.

~~~bash
d=results/desktop/granite-routing/pipeline/fallback
work=local-runs/granite-native-rebuild
bash "$d/../native/rebuild.sh" "$work"
bash "$d/reproduce.sh" "$work" local-runs/granite-fallback-replay
~~~

The [replay script](reproduce.sh) extracts the pilot and observation drivers into the new directory, links the verified model directory into the native source export if needed and changes the original diagnostic linker's two build paths in a separate copy. It uses the fresh server and checker hashes and requires the same ordered observations. A build with a different allocator decision may reject this replay. Never benchmark the diagnostic executable.
