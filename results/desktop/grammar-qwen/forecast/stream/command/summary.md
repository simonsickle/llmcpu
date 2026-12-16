# Qwen list forecasts at three draft limits

[Method](README.md) · [Statistics](captures.json) · [Launcher patch](release.patch.gz) · [Manifest](launch.sha256)

All commands returned the 24 names in order. The default command shares the 63-token diagnostic. The widest batch includes an extra target decision.

| Model | Limit | Accepted / offered | Widest batch | Output IDs | FP32 scores |
| --- | --- | ---: | ---: | ---: | ---: |
| qwen2.5-1.5b | 15 | 110 / 115 | 16 | 125 | 18,992,000 |
| qwen2.5-1.5b | 31 | 113 / 118 | 32 | 125 | 18,992,000 |
| qwen2.5-1.5b | 63 | 114 / 119 | 64 | 125 | 18,992,000 |
| qwen2.5-1.5b | default | 114 / 119 | 64 | 125 | Same check |
| qwen3-0.6b | 15 | 109 / 109 | 16 | 121 | 18,384,256 |
| qwen3-0.6b | 31 | 112 / 112 | 32 | 121 | 18,384,256 |
| qwen3-0.6b | 63 | 113 / 113 | 64 | 121 | 18,384,256 |
| qwen3-0.6b | default | 113 / 113 | 64 | 121 | Same check |

* [qwen2.5-1.5b](raw/caps122-q2-check.json.gz) · [Console](raw/caps122-q2-check.log.gz)
* [qwen3-0.6b](raw/caps122-q3-check.json.gz) · [Console](raw/caps122-q3-check.log.gz)
