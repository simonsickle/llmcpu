# Repeated Qwen4 edits on a prepared document

Restoring the survey reduced median CPU time from **7.708 to 4.828 seconds**. The CPU finished ahead of ordinary RTX 4090 decoding in all four restored pairs. The GPU finished first in all four fresh pairs and delivered text much more evenly.

The [benchmark](../../scripts/bench_document_edit.py) puts the [survey](../../scripts/bench_rewrite.py) before the instruction using the launcher's document template. The instruction changes one revision letter and requests the full report. The 764-token prompt includes 724 reusable tokens. No saved state contains the question or answer. Each restored request starts by verifying and loading the document from disk, even if the preceding request was identical.

| Device and mode | First output s | Restore s | Decode tokens/s | Longest pause s | Complete s | Range s |
|---|---:|---:|---:|---:|---:|---:|
| CPU, fresh | 3.670 | — | 170.84 | 2.782 | 7.708 | 7.502–9.265 |
| CPU, restored | 0.483 | 0.167 | 159.21 | 2.943 | 4.828 | 4.505–4.983 |
| RTX 4090, fresh | 0.319 | — | 135.88 | 0.018 | 5.392 | 5.343–5.438 |
| RTX 4090, restored | 0.212 | 0.119 | 134.66 | 0.032 | 5.323 | 5.199–5.458 |

Figures are medians of four requests per row. First output and complete time include any restore. Decode speed excludes prompt processing and restore. The longest pause measures the gap between nonempty streamed chunks after first output. Both servers stayed warm and ran one request at a time. The first device and first cache condition alternated each round.

**Preparation is separate.** A new server evaluated the document and saved its state once per device. That took 7.084 seconds on CPU (134.5 MiB) and 0.383 seconds on CUDA (80.8 MiB), excluding server startup. At these medians the CPU recovers its own preparation cost on the third edit relative to recomputing the document on CPU. A one-off edit is faster with ordinary CUDA.

The CPU used eight decode workers, 24 prompt workers, `--tuned-ops --draft extrapolate --draft-tokens 511` and the same Q4_K_M model as the GPU. Both devices kept the final prefix without intermediate rollback snapshots. CUDA used ordinary greedy generation. Giving CUDA the same proposal method is a different comparison. In the [uncached matched-planner tests](ranges-same.md), CUDA won every correct pair.

All 16 measured responses matched the expected text and stopped naturally. Every CPU proposal run matched all 689 output IDs from a separate direct CPU run, which took 43.939 seconds. The CPU accepted 684 of 684 guesses per edit and verified groups of 32, 512 and 143 positions, including the sampled anchors. The [raw measurements](document-edit.json) include hashes, device dispatch, checkpoint sizes and individual times. The CUDA client checked text and stop reason only.

Reproduce from the repository root after building and preparing the weights. The script uses a temporary directory for the synthetic checkpoints.

```powershell
.\.venv-win\Scripts\python.exe scripts\bench_document_edit.py --cuda --rounds 4
```
