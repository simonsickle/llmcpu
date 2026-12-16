# Long-context Qwen3 CPU server results

[Protocol](README.md) · [Capture hashes](captures.json) · [Build](build.json)

The 257-ID smoke test matched both arms on a cold prompt and a one-token replay. Neither process emitted the paired attention marker. Its clocks are excluded.

| Full score check | FP32 values compared | First paired dispatch position | Cached IDs per arm |
| --- | ---: | ---: | ---: |
| [check-mapped](raw/kvserver68-check-mapped.json.gz) | 19,447,808 | 2,048 | 7,424 |
| [check-mapped-avx2](raw/kvserver68-check-mapped-avx2.json.gz) | 19,447,808 | None | 7,424 |
| [check-repack](raw/kvserver68-check-repack.json.gz) | 19,447,808 | 2,048 | 7,424 |

Each row covers six distinct prompts and two cache replays. The two servers agreed on every streamed ID, response text and full-vocabulary hash within that row. No comparison across different weight layouts is implied.

## Eight paired repeats per length

The first two time columns are medians over eight requests per arm, from the first through the sixteenth streamed ID. Each includes 15 decode steps. Ratios are within-pair default times divided by the corresponding candidate times. Above one favors the candidate. Each order split has four pairs.

| Weights | Prompt IDs | Default ms | Candidate ms | Median ratio | Wins | Default first | Candidate first | Combined | Server generation ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [mapped](raw/kvserver68-time-mapped.log.gz) | 2,049 | 598.85 | 512.70 | 1.163× | 8/8 | 1.122× | 1.173× | 1.144× | 1.163× |
| [mapped](raw/kvserver68-time-mapped.log.gz) | 3,585 | 788.44 | 701.33 | 1.134× | 8/8 | 1.134× | 1.174× | 1.143× | 1.133× |
| [repack](raw/kvserver68-time-repack.log.gz) | 2,049 | 651.81 | 566.08 | 1.159× | 7/8 | 1.130× | 1.236× | 1.164× | 1.164× |
| [repack](raw/kvserver68-time-repack.log.gz) | 3,585 | 693.91 | 685.68 | 1.081× | 5/8 | 0.989× | 1.119× | 1.080× | 1.090× |

The server-generation column uses the server's own elapsed time. The compressed logs also report every ratio, first-token latency, prompt processing and whole-request time. Repeated requests reuse all but the final prompt ID in a warm CPU process.
