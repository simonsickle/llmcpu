# Qwen JSON lists from a fresh command

[Method](README.md) · [Statistics](captures.json) · [Launcher change](release.patch.gz) · [Source and binary hashes](launch.sha256)

A uses the existing 15-token schema setting. B requests an early list proposal and up to 63 verified guesses. Each command must return the same 24 names, in order, one name per line.

## qwen3-0.6b · check

[Report](raw/schema112-q3-check.json.gz) · [Log](raw/schema112-q3-check.log.gz)

Each diagnostic request used 106 input IDs and produced 121 output IDs. All 18,384,256 committed vocabulary scores per setting matched direct decoding. B accepted 113 of 113 proposals. Its widest verification batch included 64 positions.

## qwen2.5-1.5b · check

[Report](raw/schema112-q2-check.json.gz) · [Log](raw/schema112-q2-check.log.gz)

Each diagnostic request used 123 input IDs and produced 125 output IDs. All 18,992,000 committed vocabulary scores per setting matched direct decoding. B accepted 114 of 119 proposals. Its widest verification batch included 64 positions.
