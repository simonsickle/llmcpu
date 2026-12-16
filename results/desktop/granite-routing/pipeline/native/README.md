# Mapped Granite pipeline in the normal CPU build

The [graph prototype](../README.md) keeps each selected expert on a worker through gate, up, SwiGLU and down. This experiment builds the revised hook through the regular CMake targets and checks it with the same [graph observer](../v3/guard.cpp). The native checks cover arithmetic, buffer ownership and fallback behavior. They provide no request timings.

## What changed

The [release patch](release.patch.gz) applies to [3a4a11c](https://github.com/simonsickle/llmcpu/commit/3a4a11cd474f3fb723c620f3e4cc9a83a9e005e1b51d1305e6af442ff9827474). It adds a four-node hook to the private GGML CPU execution loop, a C declaration in `rows.h`, and the implementation included by `dispatch.cpp`. An active abort callback or a profiling build leaves the four original nodes in place.

Two details changed since the first prototype. The hook declines when `LLMCPU_PREFETCH` is present, including the literal value `0`. Ordinary tracing emits at most one message per worker count and down-weight type in each process. Detailed per-layer messages require both tracing and `LLMCPU_TEST_GRANITE_LAYERS=1`. The [verifier](verify.py) reconstructs the new implementation from the original prototype and the recorded delta. It checks the author patch against the final Git diff.

The two switches `LLMCPU_GRANITE_ROWS=1` and `LLMCPU_GRANITE_PIPE=1` request fusion in the patched build. A worker must also accept the graph and buffers. The original mapped rows implementation remains available to handle ineligible layers. In particular, the hook rejects an output overlapping the input activation. A real model can therefore use both implementations in one request.

## Native results

| Check | Observed |
| --- | ---: |
| Graph executions | 112 |
| Fused executions | 48 |
| Expert visits checked by the observer | 384 |
| FP32 values checked | 3,104,768 |
| Q8_K activation bytes checked | 672,768 |
| Rejected graph or execution settings | 42 |
| Separate disabled processes | 13 |

Each graph first requests a visible gate result so all four operators execute independently. The test compares gate, up, activation and down against the original row products and quantizer. It then drops the visibility requirement, fills intermediate buffers with sentinels and checks the same graph again. It checks rank placement, router weights, the final sum and each worker's assigned experts. Both down types, both orders of the first two projections and six routing patterns exercise the two- and four-worker paths. One- and three-worker runs require the ordinary graph.

The rejection tests include extra graph readers, aliased storage, duplicate or invalid IDs, different activation layouts, scales and nondefault precision. The [recorded guard driver](guard.sh) starts a separate process for each of the settings below. Every process rejected the selected synthetic input before fusion. Values in this table are appended to `LLMCPU_`.

| Gate | Disabled controls |
| --- | --- |
| Explicit request | `GRANITE_PIPE=0`, `GRANITE_PIPE=01`, `GRANITE_ROWS=0`, `STOCK=1` |
| CPU features | `AVX512=0`, `AVX512=256`, `VNNI=0` |
| Kernel selection | `NO_PAIRS=1`, `DIRECT_Q4=1`, `DIRECT_RAW=1`, `RAW_Q4=0` |
| Expert hints | `PREFETCH=0`, `PREFETCH=1` |

The normal server and desktop checker have no hidden-state observer. Only the test driver recompiles `dispatch.cpp` with `LLMCPU_TEST_GRANITE_PIPE` and links that object before the candidate's static CPU libraries. Separate native regression tests passed with defaults and again with both Granite switches and paired KV enabled. Those two 78-line logs differ only in the paired KV marker count. The build also passed the window and 9,261 prompt-cut checks and ran 353 Python tests with four skips. The original HTTP harness preflight checked its inputs and marker strings. Its marker predictions require separate validation on actual requests.

## Verify without a build

From the llmcpu root with Python 3.11 or newer, run the following. The history check requires the base commit in your local checkout. It applies the staged text edits and rebuilds the complete Git tree hash in memory.

~~~bash
d=results/desktop/granite-routing/pipeline/native
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/verify.py" --history .
python3 -BS "$d/test_verify.py"
~~~

Without `--history` the verifier checks the archived evidence alone. Pass `--source PATH` for a comparison against a source export after applying the release patch. This checks the full [335-file manifest](export.json.gz), including the original launchers and tests.

[Build identities](build.json) record GNU 14.2.0 on Linux x86-64, llama.cpp b13171, the dispatch and generated-source hashes, the linked static libraries, the exact guard and three release executables. [Build and graph transcripts](logs.json.gz) include every disabled case, observer totals and original server preflight. [Construction scripts](scripts.json.gz) contain the author patch, the delta, staged build commands and original checks. The two compressed JSON dictionaries map each original receipt name to its UTF-8 text. For example, inspect the complete guard run with

~~~bash
python3 -BS - "$d/logs.json.gz" <<'PY'
import gzip, json, sys
print(json.load(gzip.open(sys.argv[1]))["native-guard.log"], end="")
PY
~~~

## Rebuild on Linux

Use a machine with AVX-512 VNNI, GCC and G++, GNU tools, Python 3.11+, CMake 3.24+, Ninja and the clean `.deps/llama.cpp` checkout from [Linux setup](../../../../../DESKTOP.md#linux-x86-64). The pinned server source still targets AVX2 globally and selects wide kernels at runtime. The build needs no model files or downloads. Choose a parent directory with enough space for a separate CMake build.

~~~bash
d=results/desktop/granite-routing/pipeline/native
work=$(mktemp -d)
JOBS=2 bash "$d/rebuild.sh" "$work/replay"
python3 -BS "$d/verify.py" --fresh "$work/replay"
~~~

The [rebuild script](rebuild.sh) exports a clean copy of the pinned inputs, applies the patch there, builds all three targets, reruns both quantization checks and invokes the original guard including all disabled processes. Build paths can change executable and library bytes. The fresh check records their own hashes, verifies all linked input digests and checks the same source, graph totals and fallback outcomes. It compares the generated CPU hook after normalizing the five absolute includes of the private desktop source directory. The independent build does not rerun the historical Python or HTTP preflight suites.
