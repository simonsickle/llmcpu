# Checking the last incomplete window

Eight interleaved questions filled only eight places in a nine-row queue. The earlier Qwen3 partial-prefix planner kept its final row in place and reused **256 fewer prompt tokens** than the complete-block planner. The revised planner handles the end of input in both modes. It recovered the 256 tokens and moved the second answer from sixth to fourth in service order. Replies still leave in input order.

This [independent checker](audit.py) uses the archived launcher source and input token arrays. It measures cache credit and order. For model output and FP32 score comparisons, see the [rejected run](../rebuild89/correction.json) and [revised model replay](../rebuild89/summary.md). A better service rank alone cannot establish a latency improvement.

## Replay offline

Run from the repository root with Python 3.11 or later. The short form checks the regression, hand-built boundary cases and streaming behavior. The default run adds exhaustive and randomized layouts.

```sh
d=results/desktop/batching/rebuild89-oracle
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/audit.py" --smoke
python3 -BS "$d/audit.py"
python3 -BS "$d/test_archive89.py"
```

The [17 archive tests](test_archive89.py) also check that the original regression, altered observations and incomplete coverage are rejected. They use temporary copies of the archived records and simulated inventories for the coverage checks. Use the [archive verifier](../rebuild89/README.md#verify-offline) for actual run coverage.

The checker reconstructs `scripts/batch_prompts.py` and `scripts/local.py` in memory from the [original files](../rebuild83/source/preimages.json.gz) and [earlier](../rebuild83/source/release.patch.gz) and [revised](../rebuild89/source/release.patch.gz) release patches. It checks every hunk of those files at its exact offset. Applying the [overlay](../rebuild89/source/overlay.patch.gz) to the earlier launcher must produce the same bytes. SHA-256 pins cover the decompressed archives, both launchers, their common helper and the [archived Qwen3 prompt record](../prefix-blocks/window/scores/raw/window52-proof_qwen3-0.6b.json.gz). The checker reads just the two prefix widths from the helper and runs the pinned launcher code with those constants. It needs no model, server, network or Git history.

- `--batching DIR` selects the public `results/desktop/batching` directory if the script is moved. The default finds the adjacent archives.
- `--before DIR` and `--after DIR` also compare the two files in local source exports against the reconstructed releases. `--raw FILE` accepts another copy of the pinned compressed record.
- `--random N`, `--wide N` and `--seed N` change the trials. The defaults are 128, 16 and 892042. `--smoke` skips both the generated trials and the exhaustive layout grids.

## Eight interleaved questions

A full window always preserves the last request, even if input ends there. This allows the next window to start with the same prompt in cache, without reading ahead to discover whether another window exists. When a bounded read reaches the end early, no later request needs this cache state.

On [these eight questions](../prefix-blocks/window/scores/summary.md), complete-block and partial credits agree for each pair. Prompts sharing all four complete blocks leave only 64 or 65 tokens. The 64-token reserve prevents taking another 16-token tile. A full window of eight therefore reuses 5,120 tokens in each mode. At width nine the results below show how the short final window differs.

| Policy at width nine | Zero-based service order | Reused tokens | Service rank of reply two |
| --- | --- | ---: | ---: |
| Earlier partial planner with fixed endpoints | 0, 3, 6, 2, 5, 1, 4, 7 | 5,120 | 6 |
| Protected whole blocks | 0, 3, 6, 1, 4, 7, 2, 5 | 5,376 | 4 |
| Revised partial planner | 0, 3, 6, 1, 4, 7, 2, 5 | 5,376 | 4 |

## Verification results

All 13,262 small layouts agreed with exhaustive schedule search. These include every assignment of four rows over ten prompts and five rows over five nested prompts, totaling 13,125 layouts, plus 128 random layouts of two through eight requests and nine regression or boundary cases. A further 16 larger layouts passed the weighted bounds. The mock queue passed 26 comparisons of previous and revised behavior.

Across the 13,278 layouts, the previous partial planner reused fewer tokens than protected whole blocks on 828. The revised partial total equaled or exceeded the protected whole-block total in every case.

| Comparison with fixed endpoints in the same mode | More prompt tokens reused | Earlier second answer by service rank | New predecessors of reply two |
| --- | ---: | ---: | ---: |
| Protected whole blocks | 830 | 548 | 0 |
| Protected partial blocks | 1,088 | 1,277 | 0 |

The **second-answer guarantee applies within each reuse mode**. Compared across modes, the protected partial planner placed at least one additional request before the second answer on 1,096 layouts. For example, take four 48-token prompts `[A, B, A, C]`, each a repetition of one token. Whole blocks earn zero hits and serve `[0,1,2,3]`. Both partial policies serve `[0,2,1,3]` because the two A rows share 32 eligible tokens. The test counts include correlated layouts and repeated controls. They cannot predict typical workload frequencies.

## Independent checks

For each prompt, enumerate all legal complete-block and partial-tile edges individually. Each edge is identified by its full token prefix and its branch tag. Tagged terminal edges never match an ordinary block. Two prompts can only share a terminal tile if their preceding complete-block sequences and reserve classes match. Both sides keep at least 16 tail tokens for a chunk shorter than 64 or 64 tail tokens for a chunk of 64 or more. This makes each pair's credit the total weight of its shared edges, with complete edges worth 256 and terminal edges 16.

For two through eight rows the independent oracle enumerates every order starting at input zero. It first intersects the sets of predecessors of input one over **all** maximum-credit fixed-endpoint orders. It then rejects orders adding a predecessor outside that intersection. Among the rest it maximizes hit count, then minimizes the lexicographic tuple of ordered delivery ranks and then the tuple of input ordinals. The audit compares both actual planners against the same independent objective and checks evaluated prompt tokens through reply two against every optimal fixed-endpoint plan. Greedy decisions play no part in building the reference.

Wider trials check the weighted bounds below, first and last endpoints, permutations, same-mode predecessor protection and evaluated prompt tokens through reply two. They also compare complete-block tails and full-window orders directly against the previous launcher. The mock queue checks immediate first delivery in each window, no lookahead past a full window, input-order delivery despite repeated IDs and reuse of the previous served prompt. Widths include 8, 9 and 64 as well as multiple consecutive windows.

## Why the bound applies to both policies

Let `w(i,j)` be the credit in the selected mode, `H = w(0,1)`, `S = w(0,last)` and `L = min w(0,i)` over other rows. For each prefix edge of weight `q` held by `k` rows the unconstrained contribution is at most `q(k−1)`, attained by visiting that group contiguously. Call their sum `U`. Groups nest by construction, so a traversal finishing one group before leaving it attains `U`.

With both endpoints fixed, the groups on the first path at weighted depths in `(L,S]` must split around an outside row. The maximum is `U − (S−L)`. With only the second-answer constraint, the final row still cannot move ahead of the second answer. Every group on that same path at depths in `(H,S]` must therefore split. This bounds the protected score by `U − max(0,S−H)`.

When there are two or more requests, the revised traversal first serves precisely input zero and its neighbors whose overlap with zero exceeds `max(H,S)`. The extra neighbors belong to a nested group containing neither the second nor the final row. All of them must precede reply two in every fixed-endpoint optimum. They form a subset of the intersection used by the independent oracle. Other rows can also be mandatory in a fixed-endpoint solution. When `H > S`, equal-credit ordinal ties favor input one after deeper groups are exhausted. Otherwise the explicit threshold picks input one when the best remaining match is at most `S`. A contiguous traversal of the remaining groups starts from input one. Only the necessarily split groups lose one hit each. This achieves the protected bound.

For the same mode, deleting a predecessor cannot increase prefill through reply two. Bypassing it loses at most the greater of its two adjacent credits because the new neighbors share at least the smaller credit. The removed prompt itself is longer than either credit. The candidate visits the retained initial group with all available hits before moving to input one.

For the comparison across modes, extra terminal edges increase `U` by at least the increase in `S`. Any new edge shared by the first and last rows contributes its weight at least once. Also `H` cannot decrease. Thus the revised partial total is at least the protected whole-block total. This comparison is over the entire window.
