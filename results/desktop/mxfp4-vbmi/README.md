# AVX-512 VBMI for mapped MXFP4 experts

**The VBMI kernels passed the arithmetic checks. The routed graph timings favored the existing kernel.** The experimental path won 30 of 72 measured pairs on a Linux VM with an AMD EPYC 9V74 processor. All nine measured graph configurations had median baseline-to-candidate time ratios below 1×. Keep the switch off for this workload.

This [opt-in patch](candidate.patch) tests a different way to unpack the original GGUF bytes in registers. It leaves the mapped weights, activation preparation, expert selection and output queue in place. It needs no second copy of the expert weights.

| Question | Result |
|---|---|
| Does it preserve the mapped dot? | The [guard tests](native/README.md) checked 17,280 FP32 results against GGML and 19,200 against the earlier AVX-512 kernel. The two comparisons cover different, overlapping inputs. |
| How fast are routed expert graphs? | The [synthetic study](graphs/README.md) checked 1,380,188,160 FP32 outputs across nine measured trials. Median ratios were 0.9749× for single inputs and 0.9668× for pairs sharing three experts. See the [per-shape results](graphs/tables.md). |
| Does the actual model use both paths? | The [GPT-OSS 20B checks](model/README.md) observed both input counts. All 91,696,128 scores across 456 fixed positions matched the independent b13171 checker. The separate 16-step run matched all 3,217,408 scores after a 32-token prefix. |
| How was Windows compatibility checked? | The [Windows checks](native/README.md#windows-coverage) compiled COFF objects and exercised the Win64 calling convention through a Linux bridge. Native Windows inference and speed remain unmeasured. |

## What changed

The existing row operation uses 90 MXFP4 blocks for 2,880 inputs. Each 17-byte block has one E8M0 scale byte and sixteen payload bytes. The candidate reads two adjacent blocks with a mask covering 17 words. That reads exactly 34 bytes, including when the second block ends immediately before an inaccessible page.

AVX-512 VBMI byte permutations select the payload and extract the two scales from each row. The kernel combines four rows, converts the scales to the same half-scale FP32 encodings and uses the existing VNNI dot arithmetic and reduction order. It handles one or two activation vectors at a time. The flag requires the exact string `LLMCPU_MX_VBMI=1`, an enabled 512-bit path, AVX-512 VNNI, VBMI and the required OS vector state. Other widths keep their ordinary kernels.

## Verify or rebuild

The [build record](build.json) pins the original revision, resulting source tree, candidate and control file hashes and model-study binaries. The [native protocol](native/README.md) gives the exact build and replay commands. The graph and model studies keep their own raw measurements and independent verification scripts.

From the repository root, these checks use only Python 3.11 or newer and the archived native evidence.

~~~bash
D=results/desktop/mxfp4-vbmi
python3 -BS "$D/native/verify.py"
python3 -BS "$D/native/test_verify.py"
~~~
