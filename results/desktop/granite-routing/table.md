# Granite singleton results

A keeps the production scheduler. B divides selected expert rows among the three workers. Rates are medians per arm. Ratios are medians of A time divided by B time within each pair. Values above one favor B. The [protocol](README.md) explains the scope and controls.

| Layout | Products in B | Steps | A steps/s | B steps/s | Wall (wins) | CPU (wins) | A first | B first | Four trials (wins) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [repack](raw/decode54-repack.json) | all | 16 | 72.22 | 73.27 | 1.087× (9/12) | 1.076× (8/12) | 1.020× | 1.116× | 1.080× (5/6) |
| [mapped](raw/decode54-mapped.json) | all | 16 | 67.27 | 72.43 | 1.080× (10/12) | 1.077× (10/12) | 1.098× | 1.080× | 1.077× (4/6) |
| [repack](raw/decode55-long-repack.json) | all | 64 | 73.57 | 77.19 | 1.053× (12/16) | 1.057× (13/16) | 1.031× | 1.061× | 1.043× (8/8) |
| [mapped](raw/decode55-long-mapped.json) | all | 64 | 59.54 | 69.91 | 1.219× (10/16) | 1.214× (10/16) | 0.807× | 1.394× | 1.056× (5/8) |

Checked 248,920,920 FP32 values across 6 reports. This count includes one B warm-up and every timed A and B trial against each run’s own A reference. It counts repeated comparisons. The four-step checks on [repacked](raw/decode54-smoke-repack.json) and [mapped](raw/decode54-smoke-mapped.json) weights contribute to coverage only.
