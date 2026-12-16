# Overlap GPT-OSS down-projection advice with the first matrix product

A native Linux fixture checked **694,656 page probes and 330,416 advisory ranges per policy**. The original order, the instrumented control and the split schedule matched an independent enumerator on every address, length and logical byte count, in order. The [test transcript](raw/result.log) includes all enabled and disabled controls. This is a scheduling result. The fixture never reads a GGUF, computes a model output or measures latency.

## What moves

[STBLarge §4.2](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf) discusses prioritizing demand for selected experts. This CPU experiment keeps the existing [Linux layer reader](../../read-ahead.md) and changes when it advises the last of three projections.

In the [private source patch](candidate.patch.gz), worker zero first validates all three original mapped tensors. It checks and advises the gate and up matrices in graph order. If those calls requested cold pages, the worker keeps a numeric tag describing the layer, projection order and actual selected IDs. After the ordinary barrier it revalidates the tag and the three mapped tensors, submits down-projection advice and then runs its original first computation ticket. Other workers can start the first product in the meantime. The graph records completion for sibling suppression only after all three submissions succeed.

The experiment has no additional weight copy, helper thread, guessed experts or extra barrier. Its Linux callback requires the original GPT-OSS 20B MXFP4 layout, 4 KiB pages, three CPU workers, 2–64 input positions and at least 16 active experts. A one-token decode stays on the ordinary path. Next-layer prediction and this experiment cannot run together. This [candidate](down_advice.hpp) is separate from the installed reader.

## What the fixture proves

The [recorded database request](../../mxfp4-tickets/routes/database.json) provides 24 layer selections from a 32-token prompt and 64 subsequent singleton steps across 24 layers. The prompt's last layer selected experts for one output. The other 23 layers account for all multi-input cases. The fixture uses the recorded counts and masks with **synthetic tensor addresses and page residency**. It runs the patch's C++ selection and page-range visitors with simulated GGML metadata. Native tests cover changed selections, invalid ranges, nested graph ownership, interrupted advice, disabled settings, failed advice and retries. The complete operator dispatcher and OS call sites require a separate server replay.

| Quantity | Count |
| --- | ---: |
| Layer selections | 24 × 65 = 1,560 |
| Gate/up orders | 2 |
| Starting offsets within the first page | 0 and 4,095 |
| Residency fixtures | Cold, warm and mixed |
| Cases per policy | 18,720 |

For the **single cold prompt** with an aligned base and gate first, 23 layers select 569 expert slices in 143 runs of consecutive IDs. One expert has 2,880 × 2,880 coefficients, with 17 bytes per 32 coefficients. The down projection therefore covers 569 × 4,406,400 = **2,507,241,600 logical bytes**.

For a run of `n` adjacent experts with starting address `a`, the reader scans `ceil((n × 4406400 + a % 4096) / 2097152)` windows. Summing over these 143 runs gives 1,291 probes per projection. The split schedule moved **1,291 of 3,873 probes** for the eligible layers past the barrier. These numbers count requested work. Linux can ignore or merge advice, and real residency can change between probes. Delaying worker zero's first computation ticket may offset any overlap.

## Verify without a model

Use Python 3.11 or newer from the repository root. The first commands check stored digests, recompute the counts from the original route evidence and test rejection of changed inputs. The final command additionally needs the SHA-256 Git history at [the source revision](https://github.com/simonsickle/llmcpu/commit/3a4a11cd474f3fb723c620f3e4cc9a83a9e005e1b51d1305e6af442ff9827474). It independently replays both the author patch and the [staged Git diff](raw/release.patch.gz) in memory and reconstructs the [candidate source tree](raw/tree).

~~~bash
export d=results/desktop/read-ahead/down
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/verify.py"
python3 -BS "$d/test_study.py"
python3 -BS "$d/verify.py" --history
~~~

For the native replay use Linux x86-64, a C++17 compiler and the pinned b13171 headers in `.deps/llama.cpp`. This restores only the fixture sources into a fresh temporary folder. Each replay can have a new executable digest. Inputs, generated headers, counts and transcript must match the originals exactly.

~~~bash
set -euo pipefail
work=$(mktemp -d)
python3 -BS "$d/verify.py" --unpack "$work/fixture"
bash "$work/fixture/trace.sh" "$work/result"
python3 -BS "$d/verify.py" --fresh "$work/result"
~~~

The recorded digests identify the [fixture sources](raw/files.sha256), [route data and GGML headers](raw/inputs.sha256) and [native outputs](raw/outputs.sha256). A model-level check must still cover the actual callbacks, every selected weight, output score parity and the time to first and last token.
