# AVX-512 Q4_0 partial-panel checks

[Protocol](README.md) · [Input and build identities](inputs.json) · [Report hashes](SHA256SUMS)

The combined native mode checked 317,168 direct scores and 445,088 scores with guard pages. The two suites repeat shapes under different rounding modes.

The archive includes 1 of 4 profiler series with 12 prompt evaluations. Excluding the initial reference at each length in each series, 10 full final-position vectors (1,519,360 FP32 values) matched byte for byte. These are repeated comparisons on fixed token suffixes.

The [two-pair smoke check](raw/tails54-smoke.log) at 15 and 31 tokens matched both archived production vectors. Smoke times are excluded from the tables.
