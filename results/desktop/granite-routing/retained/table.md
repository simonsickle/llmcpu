# K=512 Granite comparisons

A uses individual Q6_K dots. B keeps one activation in registers over 64 adjacent output rows in the same GGML task. The [method](README.md) describes the input history, counters, timings and independent references.

| Layout | Steps | A steps/s | B steps/s | Wall (wins) | CPU (wins) | A first | B first | Four calls (wins) | Paired MAD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [mapped](raw/retained54-mapped.json) | 16 | 74.09 | 77.22 | 1.0056× (7/12) | 1.0006× (6/12) | 1.0017× | 1.0231× | 1.0322× (4/6) | 0.0554 |
| [repack](raw/retained54-repack.json) | 16 | 70.81 | 72.50 | 1.0067× (7/12) | 1.0083× (7/12) | 1.0390× | 0.9715× | 1.0382× (4/6) | 0.0452 |

Each ratio is the median of A time divided by B time. Rates are separate medians. A larger ratio favors B. MAD is the median absolute deviation of the paired wall ratios.

Checked 41,290,200 continuation scores in 4 reports against each first A pass. This counts repeated comparisons in the B warm-up and both timed arms. The two four-step checks contribute only to coverage.

| Capture | Q6_K strip gates per trial | Rows in each B trial | Full continuation hash (prefix) | Independent control |
|---|---:|---:|---|---|
| [retained54-smoke-mapped](raw/retained54-smoke-mapped.json) | 6,144 | 393,216 | `190e87ec129bae44` | [decode54-smoke-mapped](../raw/decode54-smoke-mapped.json) |
| [retained54-smoke-repack](raw/retained54-smoke-repack.json) | 6,144 | 393,216 | `fcba65e4177133e2` | [decode54-smoke-repack](../raw/decode54-smoke-repack.json) |
| [retained54-mapped](raw/retained54-mapped.json) | 24,576 | 1,572,864 | `b4e7bb798a11578e` | [decode54-mapped](../raw/decode54-mapped.json) |
| [retained54-repack](raw/retained54-repack.json) | 24,576 | 1,572,864 | `fd80d144ca490227` | [decode54-repack](../raw/decode54-repack.json) |
