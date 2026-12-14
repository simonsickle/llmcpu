# Checking the first draft state

Each row starts one local CPU server with a fixed greedy MTP limit. In the same slot it receives 256, 32, 256, 256 and 32 input tokens in that order, with no reused prompt. For each prompt the test compares the output token hash, every verification window’s proposal and acceptance counts, and the product of draft confidences rounded to six decimals. Wall times in the diagnostic trace are ignored.

| Model | Vocabulary | Limit | Output per request | Requests | Windows | Accepted / proposed |
|---|---|---:|---:|---:|---:|---:|
| qwen38 | full | 1 | 32 | 5 | 77 | 73 / 77 |
| qwen38 | full | 3 | 32 | 5 | 55 | 95 / 160 |
| qwen38 | recent | 1 | 32 | 5 | 77 | 73 / 77 |
| qwen38 | recent | 3 | 32 | 5 | 55 | 95 / 160 |
| qwen4 | full | 1 | 64 | 5 | 191 | 121 / 191 |
| qwen4 | full | 3 | 64 | 5 | 140 | 173 / 417 |
| qwen4 | recent | 1 | 64 | 5 | 194 | 118 / 194 |
| qwen4 | recent | 3 | 64 | 5 | 143 | 170 / 426 |
