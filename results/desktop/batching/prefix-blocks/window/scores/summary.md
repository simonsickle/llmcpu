# Prefix window score checks

The same eight raw requests ran in three separate CPU servers per model. Each cached policy matched fresh prefill on the prompt IDs, all 64 output IDs, all eight response texts and all 64 full FP32 row hashes in original request order. The [protocol](README.md) defines the fixed-endpoint bound. These runs contain no timing data.

## qwen3-0.6b

[Original evidence](raw/window52-proof_qwen3-0.6b.json.gz) covers 151,936 FP32 values per step and 9,723,904 values per policy.

| Policy | Cached prompt tokens | Evaluated prompt tokens | Execution order |
|---|---:|---:|---|
| fresh | 0 | 8,708 | Amina → Clara → Vera → Jacob → Fatima → Willem → Ingrid → Bruno |
| blocks | 768 | 7,940 | Amina → Clara → Vera → Jacob → Fatima → Willem → Ingrid → Bruno |
| window | 5,120 | 3,588 | Amina → Jacob → Ingrid → Vera → Willem → Clara → Fatima → Bruno |

The planner reused 4,352 more prompt tokens than input order. The fixed-endpoint upper bound was 5,120 of 8,708 input tokens. The observed window order reached that bound.

| Prefix depth in blocks | Requests sharing the prefix | Forced split | Maximum hits | Actual hits |
|---:|---|---|---:|---:|
| 1 | Amina, Clara, Jacob, Fatima, Ingrid, Bruno | yes | 4 | 4 |
| 2 | Amina, Jacob, Ingrid | no | 2 | 2 |
| 3 | Amina, Jacob, Ingrid | no | 2 | 2 |
| 4 | Amina, Jacob, Ingrid | no | 2 | 2 |
| 2 | Clara, Fatima, Bruno | no | 2 | 2 |
| 3 | Clara, Fatima, Bruno | no | 2 | 2 |
| 4 | Clara, Fatima, Bruno | no | 2 | 2 |
| 1 | Vera, Willem | no | 1 | 1 |
| 2 | Vera, Willem | no | 1 | 1 |
| 3 | Vera, Willem | no | 1 | 1 |
| 4 | Vera, Willem | no | 1 | 1 |

## granite-moe

[Original evidence](raw/window52-proof_granite-moe.json.gz) covers 49,155 FP32 values per step and 3,145,920 values per policy.

| Policy | Cached prompt tokens | Evaluated prompt tokens | Execution order |
|---|---:|---:|---|
| fresh | 0 | 9,606 | Amina → Clara → Vera → Jacob → Fatima → Willem → Ingrid → Bruno |
| blocks | 768 | 8,838 | Amina → Clara → Vera → Jacob → Fatima → Willem → Ingrid → Bruno |
| window | 5,120 | 4,486 | Amina → Jacob → Ingrid → Vera → Willem → Clara → Fatima → Bruno |

The planner reused 4,352 more prompt tokens than input order. The fixed-endpoint upper bound was 5,120 of 9,606 input tokens. The observed window order reached that bound.

| Prefix depth in blocks | Requests sharing the prefix | Forced split | Maximum hits | Actual hits |
|---:|---|---|---:|---:|
| 1 | Amina, Clara, Jacob, Fatima, Ingrid, Bruno | yes | 4 | 4 |
| 2 | Amina, Jacob, Ingrid | no | 2 | 2 |
| 3 | Amina, Jacob, Ingrid | no | 2 | 2 |
| 4 | Amina, Jacob, Ingrid | no | 2 | 2 |
| 2 | Clara, Fatima, Bruno | no | 2 | 2 |
| 3 | Clara, Fatima, Bruno | no | 2 | 2 |
| 4 | Clara, Fatima, Bruno | no | 2 | 2 |
| 1 | Vera, Willem | no | 1 | 1 |
| 2 | Vera, Willem | no | 1 | 1 |
| 3 | Vera, Willem | no | 1 | 1 |
| 4 | Vera, Willem | no | 1 | 1 |
