# Sensitivity to controls and launch order

This exploratory check follows the [original paired measurements](../summary.md). The [method](README.md) describes the 64 label assignments and their limitations. See [all pair sums and ratios](pairs.json).

## qwen3-0.6b · mode 1

| Interval | Ratio | Median | MAD | Above 1 | Off first | On first | Order r | Geometric mean | As extreme |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First token | Active | 1.0690 | 0.1369 | 8/12 | 1.0135 | 1.0956 | -0.102 | 1.0625 | 18/64 |
| First token | Controls | 1.1254 | 0.0486 | 8/12 | 1.1214 | 1.1460 | -0.033 | 1.0513 | 20/64 |
| First token | Active / controls | 1.0160 | 0.1239 | 6/12 | 1.0176 | 1.0160 | -0.042 | 1.0106 | 62/64 |
| Whole request | Active | 1.0316 | 0.0821 | 7/12 | 1.0070 | 1.0782 | -0.229 | 1.0348 | 18/64 |
| Whole request | Controls | 1.0379 | 0.1280 | 9/12 | 1.0062 | 1.1938 | -0.611 | 1.0710 | 8/64 |
| Whole request | Active / controls | 0.9975 | 0.1181 | 6/12 | 1.0772 | 0.8282 | 0.492 | 0.9663 | 32/64 |
| Prompt | Active | 1.0657 | 0.1179 | 8/12 | 1.0242 | 1.0905 | -0.068 | 1.0661 | 16/64 |
| Prompt | Controls | 1.0951 | 0.0969 | 7/12 | 1.0340 | 1.1359 | -0.163 | 1.0322 | 30/64 |
| Prompt | Active / controls | 1.0159 | 0.1227 | 6/12 | 1.0254 | 1.0159 | 0.063 | 1.0328 | 46/64 |

Pearson correlations between active and control log ratios were first token -0.181, whole request 0.289, prompt -0.068.

## qwen2.5-1.5b-q4-0 · mode 3

| Interval | Ratio | Median | MAD | Above 1 | Off first | On first | Order r | Geometric mean | As extreme |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First token | Active | 1.0797 | 0.1323 | 7/12 | 1.0145 | 1.2708 | -0.409 | 1.1356 | 6/64 |
| First token | Controls | 0.9445 | 0.0457 | 4/12 | 0.9292 | 1.0068 | -0.088 | 1.0161 | 44/64 |
| First token | Active / controls | 1.1358 | 0.0769 | 10/12 | 1.1021 | 1.1535 | -0.240 | 1.1175 | 8/64 |
| Whole request | Active | 1.0971 | 0.1663 | 8/12 | 1.0362 | 1.3095 | -0.534 | 1.1245 | 2/64 |
| Whole request | Controls | 0.9602 | 0.0625 | 4/12 | 0.9420 | 0.9935 | -0.192 | 0.9971 | 64/64 |
| Whole request | Active / controls | 1.1305 | 0.1494 | 10/12 | 1.0997 | 1.2520 | -0.260 | 1.1278 | 8/64 |
| Prompt | Active | 1.0758 | 0.1207 | 8/12 | 1.0001 | 1.2719 | -0.414 | 1.1382 | 8/64 |
| Prompt | Controls | 0.9359 | 0.0394 | 4/12 | 0.9359 | 1.0115 | -0.085 | 1.0198 | 38/64 |
| Prompt | Active / controls | 1.1313 | 0.0817 | 10/12 | 1.0980 | 1.1753 | -0.248 | 1.1162 | 8/64 |

Pearson correlations between active and control log ratios were first token -0.123, whole request -0.229, prompt -0.079.
