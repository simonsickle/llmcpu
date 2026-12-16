# Qwen3 0.6B whole-command comparison

[Method](README.md) · [Capture hashes](captures.json) · [Launcher inputs](after.sha256)

A uses ordinary chat. B adds `--tuned-ops`. All commands processed 5,242 uncached tokens and generated four tokens. Each returned `50%` and exited successfully. B enabled paired long-context decoding with prefetch, wide prompt products, key transposition and uniform mask shortcuts.

[Command check](raw/cli99-check.json.gz) · [Console](raw/cli99-check.log.gz)

[Four timed pairs](raw/cli99-time.json.gz) · [Console](raw/cli99-time.log.gz)

Each launch starts a new server. Separate medians are in milliseconds. Paired ratios divide A by B within each round. Above one favors B. Combined divides total times. AB and BA indicate which command ran first.

| Interval | A ms | B ms | Paired median | B wins | AB | BA | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Launch to process exit | 52103.27 | 34692.10 | 1.5205× | 4/4 | 1.4719× | 1.5205× | 1.4940× |
| Launch to first stdout byte | 51642.54 | 34362.16 | 1.5206× | 4/4 | 1.4749× | 1.5206× | 1.4956× |
| Server prompt processing | 50307.79 | 33062.71 | 1.5387× | 4/4 | 1.4866× | 1.5387× | 1.5097× |
| Request to first output event | 50316.85 | 33072.89 | 1.5384× | 4/4 | 1.4864× | 1.5384× | 1.5094× |
| Request to first visible event | 50316.85 | 33072.89 | 1.5384× | 4/4 | 1.4864× | 1.5384× | 1.5094× |

Command times include interpreter startup, model setup, generation and shutdown. The OS can retain model pages. Request and server times exclude setup.
