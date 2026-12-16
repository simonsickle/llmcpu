# Combined Linux CPU build

[Method](README.md) · [Binary hashes](binaries.sha256) · [Release files](release.sha256)

The [Linux build](native/build.log.gz) passed its native suites and 18 isolated attention checks.
The [Python suite](native/index-release90.log.gz) ran 385 tests with four skips. The tables include completed live checks only.

| Command | Requests | Reference | Output SHA-256 prefix |
| --- | ---: | --- | --- |
| [q3-fresh](raw/release92-cli-q3-fresh.log) | 2 | [bundle83-smoke](raw/release92-cli-q3-fresh.json.gz) | `a4b4d960438fd90a` |
| [q3-window](raw/release92-cli-q3-window.log) | 8 | [bundle89-q3-window-9](raw/release92-cli-q3-window.json.gz) | `f8aaae5de5d5c69f` |
| [q3-fields](raw/release92-cli-q3-fields.log) | 8 | [bundle89-q3-fields-9](raw/release92-cli-q3-fields.json.gz) | `ac7c7d5c043315c2` |
| [q3-eight](raw/release92-cli-q3-eight.log) | 11 | [bundle85-q3-queue-1](raw/release92-cli-q3-eight.json.gz) | `932ae48af237a4d0` |
| [granite-eight](raw/release92-cli-granite-eight.log) | 11 | [bundle85-granite-queue-1](raw/release92-cli-granite-eight.json.gz) | `657decc53cb0047f` |
| [oss-final](raw/release92-cli-oss-final.log) | 2 | [bundle83-oss-final-1](raw/release92-cli-oss-final.json.gz) | `0eb25234eaaf3a0b` |
| [q3-4096](raw/release92-cli-q3-4096.log) | 3 | [bundle83-q3-long4096-1](raw/release92-cli-q3-4096.json.gz) | `bd40b9790f7dba9c` |
| [q3-window-avx2](raw/release92-cli-q3-window-avx2.log) | 8 | [bundle89-q3-window-9-avx2](raw/release92-cli-q3-window-avx2.json.gz) | `f8aaae5de5d5c69f` |

| Score check | Requests per arm | Score rows per arm | FP32 values per arm |
| --- | ---: | --- | --- |
| [3-mapped-check](raw/release90-3-mapped-check.log) | 8 | 128 | [19,447,808](raw/release90-3-mapped-check.json.gz) |
| [3-mapped-avx2-check](raw/release90-3-mapped-avx2-check.log) | 8 | 128 | [19,447,808](raw/release90-3-mapped-avx2-check.json.gz) |
