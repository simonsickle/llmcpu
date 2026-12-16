# Qwen3 0.6B whole-command comparison

[Method](README.md) · [Capture hashes](captures.json) · [Launcher inputs](after.sha256)

A uses ordinary chat. B adds `--tuned-ops`. All commands processed 5,242 uncached tokens and generated four tokens. Each returned `50%` and exited successfully. B enabled paired long-context decoding with prefetch, wide prompt products, key transposition and uniform mask shortcuts.

[Command check](raw/cli99-check.json.gz) · [Console](raw/cli99-check.log.gz)
