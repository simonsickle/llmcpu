# GPT-OSS checks on the original 512-cell ring

Each case compares three requests with four output IDs each, or 2,413,056 FP32 values per arm. The distances count previously decoded positions past the shared block boundary. The two cache counts belong to the second and third requests. The first always starts fresh.

| Boundary | Rewind distances | Cached IDs | Fresh control | Changed rows | Same history | Changed IDs | Verdict | Evidence |
| ---: | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 768 | 10, 9 | 768, 768 | [long](../pilot/raw/long.json) | 0 | 0 | 0 | Pass | [JSON](raw/oss-ring57-768.json) · [console](raw/oss-ring57-768.txt) |
| 512 | 10, 9 | 512, 512 | live | 0 | 0 | 0 | Pass | [JSON](raw/oss-ring57-512.json) · [console](raw/oss-ring57-512.txt) |
| 1024 | 10, 9 | 1024, 1024 | live | 0 | 0 | 0 | Pass | [JSON](raw/oss-ring57-1024.json) · [console](raw/oss-ring57-1024.txt) |
| 768 | 255, 256 | 768, 768 | live | 0 | 0 | 0 | Pass | [JSON](raw/oss-ring57-768-255-256.json) · [console](raw/oss-ring57-768-255-256.txt) |
| 768 | 257, 255 | 768, 768 | live | 8 | 8 | 0 | Reject | [JSON](raw/oss-ring57-768-257-255.json) · [console](raw/oss-ring57-768-257-255.txt) |
