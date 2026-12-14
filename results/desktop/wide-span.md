# Time to complete a rewrite

The survey needs a one-letter edit. The port map needs 80 new rows from eight examples. The largest executed verification batch includes its sampled anchor. An engine suffix sets a limit on proposals. A large limit does not guarantee that a group of that size ran. All engines use full uncached chat prompts after a short warm-up. Answers stop naturally up to the same token cap. The checker compares Python syntax trees without executing the output. For prose it checks every line. A single outer Markdown fence is allowed. The latency columns show medians, including unsuccessful attempts. Matches count identical visible text and stop reason against the corresponding CPU trial. Hidden tokens are excluded from that comparison and included in time to completion. For each CPU proposal method the complete delivered token IDs, including hidden tokens, must also match direct CPU decoding. A response with no visible text at the output cap fails and leaves the visible median blank.

| Model | Task | Engine | Passed | Matches | Prompt tokens | Output tokens | First s | Visible s | End s | Tokens/s | Accepted / offered | Largest batch |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen4 | return-visit | cpu | 2/2 | — | 745 | 689 | 4.023 | 4.023 | 37.146 | 20.77 | — | — |
| qwen4 | return-visit | cpu-extrapolate-511 | 2/2 | 2/2 | 745 | 689 | 4.010 | 4.010 | 8.330 | 159.64 | 1368/1368 | 512 |
| qwen4 | return-visit | cuda | 2/2 | 2/2 | 745 | 689 | 0.124 | 0.124 | 4.869 | 145.02 | — | — |
| qwen4 | port-map | cpu | 2/2 | — | 152 | 880 | 0.905 | 0.905 | 42.320 | 21.22 | — | — |
| qwen4 | port-map | cpu-extrapolate-511 | 2/2 | 2/2 | 152 | 880 | 0.900 | 0.900 | 5.872 | 177.24 | 1750/1750 | 512 |
| qwen4 | port-map | cuda | 2/2 | 2/2 | 152 | 880 | 0.051 | 0.051 | 6.072 | 146.00 | — | — |

## Pauses during streaming

A chat event can contain more than one token. These medians include nonempty reasoning and answer chunks. The longest pause in each request excludes the initial wait for the first chunk and the final acknowledgement. A single chunk has no interval.

| Model | Task | Engine | Output chunks | Longest pause ms |
|---|---|---|---:|---:|
| qwen4 | return-visit | cpu | 688 | 126.2 |
| qwen4 | return-visit | cpu-extrapolate-511 | 688 | 3016.9 |
| qwen4 | return-visit | cuda | 688 | 21.5 |
| qwen4 | port-map | cpu | 879 | 169.5 |
| qwen4 | port-map | cpu-extrapolate-511 | 879 | 2746.1 |
| qwen4 | port-map | cuda | 879 | 22.9 |
