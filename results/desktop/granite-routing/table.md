# Granite singleton results

A keeps the production scheduler. B divides selected expert rows among the three workers. Rates are medians per arm. Ratios are medians of A time divided by B time within each pair. Values above one favor B. The [protocol](README.md) explains the scope and controls.

| Layout | Products in B | Steps | A steps/s | B steps/s | Wall (wins) | CPU (wins) | A first | B first | Four trials (wins) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [repack](raw/decode54-repack.json) | all | 16 | 72.22 | 73.27 | 1.087× (9/12) | 1.076× (8/12) | 1.020× | 1.116× | 1.080× (5/6) |
| [mapped](raw/decode54-mapped.json) | all | 16 | 67.27 | 72.43 | 1.080× (10/12) | 1.077× (10/12) | 1.098× | 1.080× | 1.077× (4/6) |
| [repack](raw/decode55-long-repack.json) | all | 64 | 73.57 | 77.19 | 1.053× (12/16) | 1.057× (13/16) | 1.031× | 1.061× | 1.043× (8/8) |
| [mapped](raw/decode55-long-mapped.json) | all | 64 | 59.54 | 69.91 | 1.219× (10/16) | 1.214× (10/16) | 0.807× | 1.394× | 1.056× (5/8) |
| [repack](raw/decode55-q4-repack.json) | q4 | 16 | 71.63 | 75.52 | 1.015× (8/12) | 1.013× (9/12) | 1.000× | 1.021× | 1.016× (5/6) |
| [mapped](raw/decode55-q4-mapped.json) | q4 | 16 | 67.80 | 74.98 | 1.077× (9/12) | 1.083× (9/12) | 1.131× | 1.028× | 1.086× (5/6) |
| [repack](raw/decode55-q6-repack.json) | q6 | 16 | 76.34 | 78.20 | 1.024× (8/12) | 1.034× (8/12) | 1.016× | 1.064× | 1.075× (4/6) |
| [mapped](raw/decode55-q6-mapped.json) | q6 | 16 | 70.08 | 73.90 | 1.000× (6/12) | 1.001× (6/12) | 0.890× | 1.013× | 0.943× (2/6) |
| [repack](raw/decode55-gate-repack.json) | gate | 16 | 81.19 | 83.14 | 1.001× (6/12) | 1.006× (6/12) | 0.995× | 1.028× | 1.047× (4/6) |
| [mapped](raw/decode55-gate-mapped.json) | gate | 16 | 72.49 | 67.35 | 1.036× (6/12) | 1.032× (6/12) | 1.168× | 0.973× | 1.091× (4/6) |
| [repack](raw/decode55-down4-repack.json) | down4 | 16 | 78.58 | 77.94 | 1.029× (7/12) | 1.003× (6/12) | 0.982× | 1.074× | 1.048× (5/6) |
| [mapped](raw/decode55-down4-mapped.json) | down4 | 16 | 70.19 | 76.49 | 1.076× (7/12) | 1.067× (7/12) | 1.076× | 1.146× | 1.121× (4/6) |

Checked 406,216,920 FP32 values across 14 reports. This count includes one B warm-up and every timed A and B trial against each run’s own A reference. It counts repeated comparisons. The four-step checks on [repacked](raw/decode54-smoke-repack.json) and [mapped](raw/decode54-smoke-mapped.json) weights contribute to coverage only.
