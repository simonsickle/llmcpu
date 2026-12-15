# Hot MXFP4 expert measurements

The [protocol](README.md) separates graph dispatch checks, synthetic timing, a counterfactual based on recorded routes and full-model runs.

The [native tests](native.log) checked 2,275,200 FP32 values across 120 graphs and two contention tests.

## Synthetic expert graphs

A ratio above one favors caching. Each row summarizes four fresh processes. Coverage refers to the fraction of selections retaining a cached ID after step eight. Total includes binding and conversion. Later covers steps 9–32 alone.

| Cohort | Coverage | First 8 | Total (wins) | Raw starts | Cache starts | Later (wins) | Step 4 excess ms | Sustained recovery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [best](raw/mxhot53-best.json) | 50% | 0.6973× | 1.0272× (2/4) | 0.8997× | 1.0758× | 1.1879× (3/4) | +160.63 | —, 27, —, 12 |

The starting arm alternates within each process. The two start columns separate total ratios by the arm that ran first at step one. Step 4 excess is cached minus raw time on the first conversion step. A dash means cumulative recovery through step 32 was never sustained.

4 processes checked 128 timed graph pairs and 4 warm-up pairs, comparing 109,486,080 FP32 values and making 114,048 additional checks against the row dot product.

## Estimated reuse on a different prompt

The [database trace](../mxfp4-tickets/routes/database.json) supplies 64 fixed singleton inputs after a 32-token prefill. The last prefill layer also contributes one singleton. The [simulation](admission.py) applies the admission rule to 18,444 selected matrix visits. It assumes every eligible conversion succeeds, with no contention. These are theoretical opportunities. No cache, timing or file residency was observed in this calculation.

| Slots | Threshold | Builds | Copies MiB | Reuses | Reuse fraction | Fixed-set upper bound |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 72 | 302.6 | 1,554 | 8.43% | 12.54% |
| 1 | 4 | 72 | 302.6 | 1,593 | 8.64% | 12.54% |
| 1 | 8 | 66 | 277.3 | 1,158 | 6.28% | 12.54% |
| 1 | 16 | 39 | 163.9 | 426 | 2.31% | 12.54% |
| 2 | 2 | 144 | 605.1 | 2,973 | 16.12% | 21.73% |
| 2 | 4 | 141 | 592.5 | 2,847 | 15.44% | 21.73% |
| 2 | 8 | 117 | 491.7 | 1,728 | 9.37% | 21.73% |
| 2 | 16 | 48 | 201.7 | 522 | 2.83% | 21.73% |

The upper bound chooses permanent slots with advance knowledge of the entire trace and builds each matrix on its first use. Newly built matrices begin contributing reuses at their next selection. This bound applies only to permanent slots on this history.

## GPT-OSS 20B checks

Each of the independent b13171, accelerated mapped and cache-enabled arms matched on input IDs, winners, SHA-256 digests of every FP32 score row and the complete score stream. Each output position has 201,088 scores.

| Workload | Scored positions | FP32 values per arm | Score SHA-256 prefix |
| --- | ---: | ---: | --- |
| [step](raw/mxhot53-step.json) | 16 | 3,217,408 | deaf7722ecb13fed |

Counters cover only eligible singleton projections in the instrumented candidate. Forty-five 64-row strips make one matrix. The final two columns count subsequent reuses among all four selected matrix visits per observation. First conversions are excluded from the numerator.

| Workload | Observations | Admitted | Built strips | Reused strips | Busy | Visits reused | Fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [step](raw/mxhot53-step.json) | 1,155 | 132 | 5,940 | 11,880 | 0 | 264 / 4,620 | 5.71% |
