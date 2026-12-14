# Local inference latency

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

Trim compares all prefixes after generating an MTP draft. Every option pays the time already spent drafting. The main model only checks the retained prefix, which may be empty. Reported proposal counts cover tokens sent to verification.

Auto uses three Qwen MTP or four Inkling DSpark proposals. Seven raises the cap to seven. Budget chooses when to stop within that cap from this request’s costs and observed matches. Recent limits only the draft vocabulary. The main model checks every proposal. The code task completes a Python merge function without an input implementation. See the [cost model](matrix-methods.md#when-to-stop-proposing-tokens).

Hybrid-span tries a copy, edit or numeric continuation of up to 511 tokens. If no match is found, the neural head uses its own cap. Trim and block allow up to seven guesses, or fifteen for trim engines with long in their name.

Fifteen allows up to 15 sequential Qwen proposals. Budget-long can stop before that cap. The draft must earn back every extra step through accepted target tokens.

## qwen38

GGUF `Qwen3.8-27B-Q4_K_M.gguf`, context window of 4,096 tokens.

All CPU variants use the same additional kernels from `--tuned-ops` with these `LLMCPU_` settings, `DELTA_PIPE=1`, `GROUPED_KV=1`.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.313 | 2.791 | 2.791 | 3.003 | Paris |
| cpu-trim-span-long-recent | 0.438 | 2.160 | 2.160 | 2.519 | Paris |
| cpu-budget-long-recent | 0.440 | 2.172 | 2.172 | 2.529 | Paris |
| cuda | 6.500 | 6.569 | 6.569 | 6.596 | Paris |

| Tokens in → out | cpu end s | cpu-trim-span-long-recent end s | cpu-budget-long-recent end s | cuda end s | cpu / cpu-trim-span-long-recent | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | 14.111 | 7.092 | 6.422 | 1.266 | 1.99× | 11.14× | 2/2 |
| 256 → 64 | 16.896 | 11.382 | 11.475 | 1.309 | 1.48× | 12.91× | 2/2 |
| 21 code → 96 | 19.849 | 8.374 | 8.222 | 1.875 | 2.37× | 10.59× | 2/2 |
| 88 copy → 48 | 11.051 | 2.787 | 3.587 | 0.958 | 3.97× | 11.53× | 2/2 |
| 323 edit → 112 | 28.148 | 7.957 | 9.897 | 2.261 | 3.54× | 12.45× | 2/2 |

Gap max is the median of the longest pauses between token IDs in each request. A few long verification passes can be invisible at the 95th percentile. An em dash marks one-token answers or measurements without this field.

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-trim-span-long-recent trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Gap max ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 64 | 1298.4 | 1298.4 | 201.8 | 214.8 | 221.0 | 4.92 | 14.111 | 13.705–14.517 | — |
| cpu-trim-span-long-recent | 32 → 64 | 693.9 | 693.9 | 0.0 | 298.8 | 702.0 | 9.88 | 7.092 | 6.714–7.470 | 2/2 |
| cpu-budget-long-recent | 32 → 64 | 620.5 | 620.5 | 0.1 | 283.2 | 365.1 | 10.86 | 6.422 | 6.397–6.447 | 2/2 |
| cuda | 32 → 64 | 44.5 | 44.5 | 19.3 | 20.1 | 22.9 | 51.57 | 1.266 | 1.261–1.272 | 0/2 |
| cpu | 256 → 64 | 4053.4 | 4053.4 | 202.3 | 219.5 | 222.5 | 4.91 | 16.896 | 16.724–17.068 | — |
| cpu-trim-span-long-recent | 256 → 64 | 3896.3 | 3896.3 | 0.1 | 298.3 | 485.8 | 8.43 | 11.382 | 11.144–11.619 | 2/2 |
| cpu-budget-long-recent | 256 → 64 | 4151.5 | 4151.5 | 0.1 | 308.5 | 378.1 | 8.61 | 11.475 | 11.031–11.919 | 2/2 |
| cuda | 256 → 64 | 86.9 | 86.9 | 19.3 | 19.6 | 22.7 | 51.57 | 1.309 | 1.306–1.312 | 0/2 |
| cpu | 21 code → 96 | 525.7 | 525.7 | 201.5 | 218.1 | 225.5 | 4.92 | 19.849 | 19.800–19.898 | — |
| cpu-trim-span-long-recent | 21 code → 96 | 564.6 | 564.6 | 0.0 | 333.0 | 431.7 | 12.17 | 8.374 | 8.244–8.505 | 2/2 |
| cpu-budget-long-recent | 21 code → 96 | 521.4 | 521.4 | 0.0 | 331.4 | 433.5 | 12.34 | 8.222 | 8.125–8.318 | 2/2 |
| cuda | 21 code → 96 | 36.0 | 36.0 | 19.3 | 19.7 | 21.2 | 51.59 | 1.875 | 1.873–1.877 | 0/2 |
| cpu | 88 copy → 48 | 1509.1 | 1509.1 | 201.2 | 214.3 | 218.0 | 4.93 | 11.051 | 11.015–11.086 | — |
| cpu-trim-span-long-recent | 88 copy → 48 | 1506.5 | 1506.5 | 0.0 | 0.1 | 758.7 | 36.74 | 2.787 | 2.771–2.802 | 2/2 |
| cpu-budget-long-recent | 88 copy → 48 | 1903.2 | 1903.2 | 0.0 | 515.7 | 632.4 | 28.13 | 3.587 | 3.326–3.848 | 2/2 |
| cuda | 88 copy → 48 | 46.9 | 46.9 | 19.3 | 19.5 | 22.8 | 51.59 | 0.958 | 0.958–0.958 | 2/2 |
| cpu | 323 edit → 112 | 5500.1 | 5710.5 | 202.4 | 219.6 | 223.5 | 4.90 | 28.148 | 27.262–29.034 | — |
| cpu-trim-span-long-recent | 323 edit → 112 | 5246.8 | 5790.3 | 0.0 | 0.1 | 1527.0 | 41.03 | 7.957 | 7.479–8.434 | 2/2 |
| cpu-budget-long-recent | 323 edit → 112 | 5574.6 | 6102.2 | 0.0 | 510.1 | 700.7 | 25.75 | 9.897 | 8.815–10.980 | 2/2 |
| cuda | 323 edit → 112 | 111.5 | 134.4 | 19.3 | 19.5 | 22.9 | 51.65 | 2.261 | 2.252–2.269 | 2/2 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-trim-span-long-recent | 32 → 64 | 82 | 138 | 59.4% | 2/2 | +49.7% |
| cpu-trim-span-long-recent | 256 → 64 | 72 | 160 | 45.0% | 2/2 | +32.6% |
| cpu-trim-span-long-recent | 21 code → 96 | 138 | 234 | 59.0% | 2/2 | +57.8% |
| cpu-trim-span-long-recent | 88 copy → 48 | 90 | 90 | 100.0% | 2/2 | +74.8% |
| cpu-trim-span-long-recent | 323 edit → 112 | 216 | 216 | 100.0% | 2/2 | +71.7% |
| cpu-budget-long-recent | 32 → 64 | 82 | 142 | 57.7% | 2/2 | +54.5% |
| cpu-budget-long-recent | 256 → 64 | 72 | 168 | 42.9% | 2/2 | +32.1% |
| cpu-budget-long-recent | 21 code → 96 | 138 | 240 | 57.5% | 2/2 | +58.6% |
| cpu-budget-long-recent | 88 copy → 48 | 88 | 88 | 100.0% | 2/2 | +67.5% |
| cpu-budget-long-recent | 323 edit → 112 | 204 | 210 | 97.1% | 2/2 | +64.8% |
