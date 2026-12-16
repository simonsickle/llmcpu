# Qwen3 0.6B streamed requests by CPU placement

[Method](README.md) · [Raw record hashes](captures.json) · [Native build](build.json)

Both arms use one resident CPU server per placement and the same executable. Only one server runs at a time. The candidate enables paired AVX-512 attention on eligible singleton operations. Baseline and candidate must agree within the same placement, instruction setting and weight layout.

## Output checks

| Record | CPU IDs | FP32 values compared | Cached tokens per arm | First paired position |
| --- | --- | ---: | ---: | ---: |
| [2-mapped-check](raw/kvspread80-2-mapped-check.json.gz) | 0, 2 | 19,447,808 | 7,424 | 2,048 |
| [2-mapped-smoke](raw/kvspread80-2-mapped-smoke.json.gz) | 0, 2 | 4,861,952 | 256 | None |

Positions are zero-based. Full checks use six prompts and two cache replays. Smoke checks use a short prompt and one cache replay. All count one comparison per FP32 vocabulary element. Within each record, the two servers agreed on the returned tokens, text and every score-vector digest.
