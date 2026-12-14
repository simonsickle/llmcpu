# Single-token expert scheduling on the i9-13900K

Each graph selects eight experts in a rotating order. One input means all experts receive the same vector. Eight means each gets a different one. Each CPU worker quantizes its own copy of the inputs it needs and handles consecutive output rows. The control uses the original shared quantization buffer and routing table.

Before timing, the probe compares all output floats against the original single-vector kernels, including disabled routes. The checksum covers the full cycle of expert IDs. The graph timings include synchronization. Each speedup divides the median reference time by the median time with direct dispatch.

## Q4_K single-token experts on 8 workers

[Raw trials](cache/cores-moe4.jsonl) use affinity `0x5555` and 256 measurements per configuration over 4 rounds.

| Width | Rows | Inputs | Cores per expert | Reference ms | Plan ms | Speedup |
|---:|---:|---:|---|---:|---:|---:|
| 512 | 2,048 | 1 | 1 | 0.059 | 0.055 | 1.065× |
| 512 | 2,048 | 1 | 2 | 0.059 | 0.055 | 1.065× |
| 512 | 2,048 | 1 | 4 | 0.059 | 0.057 | 1.027× |
| 512 | 2,048 | 1 | 8 | 0.059 | 0.057 | 1.034× |
| 512 | 2,048 | 8 | 1 | 0.056 | 0.054 | 1.028× |
| 512 | 2,048 | 8 | 2 | 0.056 | 0.059 | 0.956× |
| 512 | 2,048 | 8 | 4 | 0.056 | 0.056 | 1.009× |
| 512 | 2,048 | 8 | 8 | 0.056 | 0.057 | 0.989× |
| 2,048 | 512 | 1 | 1 | 0.055 | 0.058 | 0.951× |
| 2,048 | 512 | 1 | 2 | 0.055 | 0.059 | 0.945× |
| 2,048 | 512 | 1 | 4 | 0.055 | 0.058 | 0.958× |
| 2,048 | 512 | 1 | 8 | 0.055 | 0.057 | 0.967× |
| 2,048 | 512 | 8 | 1 | 0.058 | 0.057 | 1.018× |
| 2,048 | 512 | 8 | 2 | 0.058 | 0.058 | 0.998× |
| 2,048 | 512 | 8 | 4 | 0.058 | 0.059 | 0.981× |
| 2,048 | 512 | 8 | 8 | 0.058 | 0.063 | 0.920× |
| 2,304 | 2,304 | 1 | 1 | 0.262 | 0.264 | 0.993× |
| 2,304 | 2,304 | 1 | 2 | 0.262 | 0.261 | 1.002× |
| 2,304 | 2,304 | 1 | 4 | 0.262 | 0.269 | 0.972× |
| 2,304 | 2,304 | 1 | 8 | 0.262 | 0.256 | 1.023× |
| 2,304 | 2,304 | 8 | 1 | 0.262 | 0.263 | 0.997× |
| 2,304 | 2,304 | 8 | 2 | 0.262 | 0.261 | 1.006× |
| 2,304 | 2,304 | 8 | 4 | 0.262 | 0.259 | 1.014× |
| 2,304 | 2,304 | 8 | 8 | 0.262 | 0.248 | 1.057× |

## Q5_0 single-token experts on 8 workers

[Raw trials](cache/cores-moe5.jsonl) use affinity `0x5555` and 256 measurements per configuration over 4 rounds.

| Width | Rows | Inputs | Cores per expert | Reference ms | Plan ms | Speedup |
|---:|---:|---:|---|---:|---:|---:|
| 1,152 | 2,304 | 1 | 1 | 0.160 | 0.161 | 0.993× |
| 1,152 | 2,304 | 1 | 2 | 0.160 | 0.159 | 1.003× |
| 1,152 | 2,304 | 1 | 4 | 0.160 | 0.160 | 0.998× |
| 1,152 | 2,304 | 1 | 8 | 0.160 | 0.161 | 0.995× |
| 1,152 | 2,304 | 8 | 1 | 0.160 | 0.161 | 0.993× |
| 1,152 | 2,304 | 8 | 2 | 0.160 | 0.161 | 0.993× |
| 1,152 | 2,304 | 8 | 4 | 0.160 | 0.163 | 0.983× |
| 1,152 | 2,304 | 8 | 8 | 0.160 | 0.161 | 0.990× |

## Q8_0 single-token experts on 8 workers

[Raw trials](cache/cores-moe8.jsonl) use affinity `0x5555` and 256 measurements per configuration over 4 rounds.

| Width | Rows | Inputs | Cores per expert | Reference ms | Plan ms | Speedup |
|---:|---:|---:|---|---:|---:|---:|
| 1,152 | 2,304 | 1 | 1 | 0.234 | 0.246 | 0.953× |
| 1,152 | 2,304 | 1 | 2 | 0.234 | 0.225 | 1.039× |
| 1,152 | 2,304 | 1 | 4 | 0.234 | 0.240 | 0.974× |
| 1,152 | 2,304 | 1 | 8 | 0.234 | 0.244 | 0.960× |
| 1,152 | 2,304 | 8 | 1 | 0.232 | 0.247 | 0.939× |
| 1,152 | 2,304 | 8 | 2 | 0.232 | 0.250 | 0.927× |
| 1,152 | 2,304 | 8 | 4 | 0.232 | 0.238 | 0.976× |
| 1,152 | 2,304 | 8 | 8 | 0.232 | 0.241 | 0.962× |
