# Long edits and continuations with up to 511 proposals

This is a single exploratory run. A low-priority compiler and test process overlapped parts of it. Use this pass to check answers, verify group sizes and identify wasted computation. Repeat the timings in isolation before picking a default.

The CPU accepted all 683 proposals with the 255-token splice limit for the survey. Its 151.83 tokens/s after prefill exceeded CUDA’s 145.76 in this trial. The CPU took 4.709 seconds to deliver the first token and 9.251 seconds to finish. CUDA needed 0.146 and 4.866 seconds. The 511-token splice limit made one 512-position target batch possible and saved no time here.

On the table continuation the extrapolation engine proposed 1,066 tokens for 880 output positions. It accepted 868 guesses. The [execution log](wide-pilot/qwen4-cpu-extrapolate-511.json) shows four target groups of 45, 512, 512 and 315. The last group rechecked the accepted prefix and correction after restoring a checkpoint. Limiting work that runs past the requested range is the next test.

The survey needs a one-letter edit. The port map needs 80 new rows from eight examples. The largest executed verification batch includes its sampled anchor. An engine suffix sets a limit on proposals. A large limit does not guarantee that a group of that size ran. All engines use full uncached chat prompts after a short warm-up. Answers stop naturally up to the same token cap. The checker compares Python syntax trees without executing the output. For prose it checks every line. A single outer Markdown fence is allowed. The latency columns show medians, including unsuccessful attempts. Matches count identical visible text and stop reason against the corresponding CPU trial. Hidden tokens are excluded from that comparison and included in time to completion. For each CPU proposal method the complete delivered token IDs, including hidden tokens, must also match direct CPU decoding. A response with no visible text at the output cap fails and leaves the visible median blank.

| Model | Task | Engine | Passed | Matches | Prompt tokens | Output tokens | First s | Visible s | End s | Tokens/s | Accepted / offered | Largest batch |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen4 | return-visit | cpu | 1/1 | — | 745 | 689 | 4.761 | 4.761 | 38.895 | 20.16 | — | — |
| qwen4 | return-visit | cpu-splice-255 | 1/1 | 1/1 | 745 | 689 | 4.709 | 4.709 | 9.251 | 151.83 | 683/683 | 256 |
| qwen4 | return-visit | cpu-splice-511 | 1/1 | 1/1 | 745 | 689 | 4.932 | 4.932 | 9.598 | 147.74 | 684/684 | 512 |
| qwen4 | return-visit | cpu-extrapolate-511 | 1/1 | 1/1 | 745 | 689 | 4.603 | 4.603 | 12.809 | 84.09 | 671/722 | 486 |
| qwen4 | return-visit | cuda | 1/1 | 1/1 | 745 | 689 | 0.146 | 0.146 | 4.866 | 145.76 | — | — |
| qwen4 | port-map | cpu | 1/1 | — | 152 | 880 | 0.896 | 0.896 | 42.825 | 20.96 | — | — |
| qwen4 | port-map | cpu-splice-255 | 1/1 | 1/1 | 152 | 880 | 0.970 | 0.970 | 9.923 | 98.18 | 838/967 | 45 |
| qwen4 | port-map | cpu-splice-511 | 1/1 | 1/1 | 152 | 880 | 0.928 | 0.928 | 9.978 | 97.13 | 838/967 | 45 |
| qwen4 | port-map | cpu-extrapolate-511 | 1/1 | 1/1 | 152 | 880 | 0.906 | 0.906 | 9.374 | 103.94 | 868/1066 | 512 |
| qwen4 | port-map | cuda | 1/1 | 1/1 | 152 | 880 | 0.055 | 0.055 | 6.043 | 146.79 | — | — |
