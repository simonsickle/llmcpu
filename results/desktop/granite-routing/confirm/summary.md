# Granite row recommendations on one Linux VM

[How to repeat and interpret the check](README.md)

Compatibility checks passed for [2 workers, mapped](raw/confirm58-smoke-2-mapped.json), [3 workers, repack](raw/confirm58-smoke-3-repack.json), [4 workers, mapped](raw/confirm58-smoke-4-mapped.json). Their single-pair timings are excluded.

Each row uses six matched pairs. Wall and after-first ratios divide usual time by rows time inside each pair. Values above one favor rows.

| Workers | Layout | Usual ms | Rows ms | Wall | Wins | After first | Usual first¹ | Rows first¹ | Recommendation |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | [mapped](raw/confirm58-pairs-2-mapped.json) | 3631.4 | 3456.2 | 1.0143 | 4/6 | 1.0598 | 0.9688 / 1.0144 | 1.0251 / 1.0637 | [Keep usual](raw/confirm58-pairs-2-mapped.log) |
| 2 | [repack](raw/confirm58-pairs-2-repack.json) | 3486.8 | 3277.3 | 1.0189 | 5/6 | 1.0397 | 1.0113 / 1.0494 | 1.0265 / 1.0299 | [Keep usual](raw/confirm58-pairs-2-repack.log) |
| 3 | [mapped](raw/confirm58-pairs-3-mapped.json) | 2847.6 | 2790.6 | 1.0347 | 4/6 | 1.0457 | 1.0778 / 1.1433 | 0.9461 / 0.9680 | [Keep usual](raw/confirm58-pairs-3-mapped.log) |
| 3 | [repack](raw/confirm58-pairs-3-repack.json) | 2964.2 | 2885.6 | 1.0227 | 5/6 | 1.0744 | 1.0091 / 1.0875 | 1.0362 / 1.0456 | [Keep usual](raw/confirm58-pairs-3-repack.log) |

¹ Each launch-order column shows wall / after-first ratios across three pairs. Milliseconds are separate medians of the summed request times for each arm. Ratios use paired medians.

## Breakdown by input length

Each prompt column shows wall / after-first ratios. First token uses the client clock. Prompt and generation use the server clocks. MAD is the median absolute deviation of the six wall ratios.

| Workers | Layout | 32 tokens | 128 tokens | 509 tokens | First token | Prompt | Generation | MAD |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | mapped | 1.0866 / 1.1559 | 1.1256 / 1.1624 | 0.9443 / 0.9839 | 0.9766 | 0.9768 | 1.0610 | 0.0727 |
| 2 | repack | 1.0631 / 1.0291 | 1.1029 / 1.0821 | 1.0086 / 1.0803 | 1.0303 | 1.0305 | 1.0376 | 0.0380 |
| 3 | mapped | 1.1561 / 1.1991 | 1.0576 / 1.0918 | 0.9473 / 0.9125 | 0.9530 | 0.9553 | 1.0490 | 0.0659 |
| 3 | repack | 1.0332 / 1.0405 | 1.0557 / 1.1467 | 1.0179 / 1.1253 | 0.9690 | 0.9652 | 1.0768 | 0.0514 |

## Reasons to keep the usual schedule

- 2 workers, mapped — wall time gain too small or inconsistent. both launch orders must improve wall time and time after first token. over 3% slower for 509_wall.
- 2 workers, repack — wall time gain too small or inconsistent.
- 3 workers, mapped — wall time gain too small or inconsistent. both launch orders must improve wall time and time after first token. over 3% slower for prompt, first_token, 509_wall, 509_after_first.
- 3 workers, repack — wall time gain too small or inconsistent. over 3% slower for prompt, first_token.
