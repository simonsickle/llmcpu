# Greedy transitions in the Inkling 2 draft

Inkling's DSpark block conditions each prediction on the previous winner. The direct path reads the same scores and selects the last maximum in AVX2. The reference also constructs a distribution over 64 tokens for stochastic decoding. The check builds both paths, compares each intermediate ID and returns the original ID.

Every measured request evaluates its entire prompt after a separate warm-up. Times are medians in seconds, gaps are in milliseconds, and decode rate excludes prompt work. Engines run in separate blocks. The output comparison also requires the same numbers of proposed and accepted tokens within each vocabulary setting. The recent list can change proposals.

## Full draft vocabulary

The check matched 327 intermediate choices. Each block proposes up to 4 tokens.

| Input → output | Graph | TTFT | Gap p95 | Gap max | Decode t/s | End | Speedup | Accepted | Same |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | original | 0.451 | 147.3 | 176.5 | 17.27 | 4.099 | 1.00× | 37/100 | 3/3 |
| 32 → 64 | AVX2 | 0.458 | 143.8 | 170.2 | 17.64 | 4.006 | 1.02× | 37/100 | 3/3 |
| copy → 64 | original | 0.971 | 147.6 | 172.3 | 31.53 | 2.974 | 1.00× | 49/52 | 3/3 |
| copy → 64 | AVX2 | 0.947 | 149.7 | 178.5 | 31.20 | 2.990 | 0.99× | 49/52 | 3/3 |
| code → 64 | original | 0.424 | 148.3 | 155.5 | 29.22 | 2.543 | 1.00× | 48/60 | 3/3 |
| code → 64 | AVX2 | 0.367 | 145.3 | 184.8 | 28.41 | 2.588 | 0.98× | 48/60 | 3/3 |
| zh → 64 | original | 0.434 | 155.6 | 189.8 | 10.87 | 6.212 | 1.00× | 22/158 | 3/3 |
| zh → 64 | AVX2 | 0.406 | 152.2 | 172.6 | 11.25 | 6.036 | 1.03× | 22/158 | 3/3 |

## Recent candidate list

The check matched 351 intermediate choices. Each block proposes up to 4 tokens.

| Input → output | Graph | TTFT | Gap p95 | Gap max | Decode t/s | End | Speedup | Accepted | Same |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | original | 0.431 | 152.2 | 191.6 | 15.23 | 4.556 | 1.00× | 33/116 | 3/3 |
| 32 → 64 | AVX2 | 0.420 | 146.4 | 205.7 | 15.67 | 4.613 | 0.99× | 33/116 | 3/3 |
| copy → 64 | original | 0.963 | 141.6 | 163.9 | 32.88 | 2.889 | 1.00× | 49/52 | 3/3 |
| copy → 64 | AVX2 | 0.946 | 141.8 | 193.7 | 33.05 | 2.853 | 1.01× | 49/52 | 3/3 |
| code → 64 | original | 0.441 | 138.8 | 153.9 | 29.22 | 2.691 | 1.00× | 47/64 | 3/3 |
| code → 64 | AVX2 | 0.383 | 135.7 | 151.3 | 29.21 | 2.567 | 1.05× | 47/64 | 3/3 |
| zh → 64 | original | 0.429 | 147.9 | 181.5 | 11.64 | 5.837 | 1.00× | 22/158 | 3/3 |
| zh → 64 | AVX2 | 0.412 | 145.0 | 189.7 | 11.78 | 5.743 | 1.02× | 22/158 | 3/3 |
