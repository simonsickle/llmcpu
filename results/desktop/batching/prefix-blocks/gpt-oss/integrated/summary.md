# GPT-OSS one-slot checks on the original SWA ring

Each score check compares the same server with its guard disabled, enabled with fresh prefill and enabled with prefix reuse. Score counts are for one reference arm. Cache counts are for the reuse arm in request order. A passing comparison includes every delivered ID, visible text, stop reason, expected hit and full 201,088-value FP32 score digest.

| Case | Inputs | IDs | EOS stops | FP32 values | Reused IDs | Result | Records |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| quick | 3 | 12 | 0 | 2,413,056 | 0, 256, 256 | Pass | [JSON](raw/ossblocks58-quick.json) · [console](raw/ossblocks58-quick.txt) |
| aligned | 3 | 12 | 0 | 2,413,056 | 0, 768, 768 | Pass | [JSON](raw/ossblocks58-aligned.json) · [console](raw/ossblocks58-aligned.txt) |
| edges | 8 | 21 | 0 | 4,222,848 | 0, 0, 0, 0, 256, 256, 256, 0 | Pass | [JSON](raw/ossblocks58-edges.json) · [console](raw/ossblocks58-edges.txt) |
| limits | 6 | 21 | 0 | 4,222,848 | 0, 768, 768, 0, 768, 0 | Pass | [JSON](raw/ossblocks58-limits.json) · [console](raw/ossblocks58-limits.txt) |
| recovery | 4 | 16 | 0 | 3,217,408 | 0, 0, 768, 768 | Pass | [JSON](raw/ossblocks58-recovery.json) · [console](raw/ossblocks58-recovery.txt) |
| directory | 5 | 40 | 0 | 8,043,520 | 0, 512, 512, 512, 512 | Pass | [JSON](raw/ossblocks58-directory.json) · [console](raw/ossblocks58-directory.txt) |
| chat | 3 | 54 | 3 | 10,858,752 | 0, 256, 256 | Pass | [JSON](raw/ossblocks58-chat.json) · [console](raw/ossblocks58-chat.txt) |
| final | 3 | 6 | 3 | 1,206,528 | 0, 256, 256 | Pass | [JSON](raw/ossblocks58-final.json) · [console](raw/ossblocks58-final.txt) |

## directory paired timings

[JSON](raw/ossblocks58-time-directory.json) · [console](raw/ossblocks58-time-directory.txt)

Four independent pairs, alternating recompute first, reuse first, reuse first, recompute first. Time columns give separate medians in seconds. Ratios give the median of the four recompute times divided by their paired reuse times. MAD is the median absolute deviation of these ratios.

| Phase | Recompute s | Reuse s | Ratio | Wins | MAD | Recompute first | Reuse first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequence | 65.672 | 21.922 | 2.984× | 4/4 | 0.091 | 2.984× | 2.988× |
| Setup plus sequence | 66.010 | 22.401 | 2.943× | 4/4 | 0.078 | 2.943× | 2.934× |
| Later | 53.731 | 8.586 | 6.259× | 4/4 | 0.204 | 6.259× | 6.147× |
| Later first | 50.878 | 5.902 | 8.605× | 4/4 | 0.284 | 8.605× | 8.729× |
| Later prompts | 50.869 | 5.895 | 8.614× | 4/4 | 0.275 | 8.614× | 8.750× |
| Later generation | 2.722 | 2.865 | 0.988× | 2/4 | 0.097 | 1.107× | 0.892× |
| First request | 12.513 | 13.335 | 0.902× | 1/4 | 0.068 | 0.878× | 0.944× |
| Setup | 0.346 | 0.479 | 0.847× | 1/4 | 0.237 | 1.079× | 0.737× |

## chat paired timings

[JSON](raw/ossblocks58-time-chat.json) · [console](raw/ossblocks58-time-chat.txt)

Four independent pairs, alternating recompute first, reuse first, reuse first, recompute first. Time columns give separate medians in seconds. Ratios give the median of the four recompute times divided by their paired reuse times. MAD is the median absolute deviation of these ratios.

| Phase | Recompute s | Reuse s | Ratio | Wins | MAD | Recompute first | Reuse first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequence | 23.151 | 14.363 | 1.575× | 4/4 | 0.132 | 1.477× | 1.637× |
| Setup plus sequence | 23.431 | 14.708 | 1.559× | 4/4 | 0.131 | 1.466× | 1.617× |
| Later | 15.644 | 6.224 | 2.426× | 4/4 | 0.218 | 2.263× | 2.591× |
| Later first | 12.756 | 3.449 | 3.633× | 4/4 | 0.348 | 3.333× | 3.816× |
| Later prompts | 12.754 | 3.448 | 3.633× | 4/4 | 0.360 | 3.333× | 3.828× |
| Later generation | 2.823 | 2.774 | 0.934× | 1/4 | 0.015 | 0.934× | 1.018× |
| First request | 7.576 | 8.202 | 0.923× | 1/4 | 0.064 | 0.855× | 0.957× |
| Setup | 0.296 | 0.331 | 0.898× | 0/4 | 0.052 | 0.921× | 0.850× |
