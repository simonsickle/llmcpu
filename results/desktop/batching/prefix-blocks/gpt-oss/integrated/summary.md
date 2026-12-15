# GPT-OSS one-slot checks on the original SWA ring

Each score check compares the same server with its guard disabled, enabled with fresh prefill and enabled with prefix reuse. Score counts are for one reference arm. Cache counts are for the reuse arm in request order. A passing comparison includes every delivered ID, visible text, stop reason, expected hit and full 201,088-value FP32 score digest.

| Case | Inputs | IDs | EOS stops | FP32 values | Reused IDs | Result | Records |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| quick | 3 | 12 | 0 | 2,413,056 | 0, 256, 256 | Pass | [JSON](raw/ossblocks58-quick.json) · [console](raw/ossblocks58-quick.txt) |
| aligned | 3 | 12 | 0 | 2,413,056 | 0, 768, 768 | Pass | [JSON](raw/ossblocks58-aligned.json) · [console](raw/ossblocks58-aligned.txt) |
| edges | 8 | 21 | 0 | 4,222,848 | 0, 0, 0, 0, 256, 256, 256, 0 | Pass | [JSON](raw/ossblocks58-edges.json) · [console](raw/ossblocks58-edges.txt) |
| recovery | 4 | 16 | 0 | 3,217,408 | 0, 0, 768, 768 | Pass | [JSON](raw/ossblocks58-recovery.json) · [console](raw/ossblocks58-recovery.txt) |
| directory | 5 | 40 | 0 | 8,043,520 | 0, 512, 512, 512, 512 | Pass | [JSON](raw/ossblocks58-directory.json) · [console](raw/ossblocks58-directory.txt) |
| chat | 3 | 54 | 3 | 10,858,752 | 0, 256, 256 | Pass | [JSON](raw/ossblocks58-chat.json) · [console](raw/ossblocks58-chat.txt) |

This subset contains correctness evidence only.
