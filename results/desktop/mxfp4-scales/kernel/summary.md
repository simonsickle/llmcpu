# One-input MXFP4 scale lookup

[Protocol](README.md) · [Guard log](raw/guards/normal.log) · [Build](raw/build.log)

Each trial processes 141,004,800 logical weight bytes on one CPU. Times are independent median wall milliseconds. Ratios divide current time by candidate time within a pair. A win requires a shorter candidate wall time.

| Banks | Misses per sweep | Current ms | Candidate ms | Wall | CPU | Wins | Current first | Candidate first |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1](raw/resident.jsonl) | 2 / 720 | 8.569 | 10.136 | 0.8399× | 0.8399× | 0/12 | 0.8259× | 0.8405× |
| [32](raw/stream.jsonl) | 70 / 23,040 | 10.859 | 12.495 | 0.8697× | 0.8697× | 0/12 | 0.8586× | 0.8697× |

The two synthetic runs compared 2,851,200 FP32 outputs with GGML across untimed coverage passes, warm-ups and timed trials. The one-bank trial checks the final output after 32 sweeps. A separate native guard checked 74,616 FP32 values.
