# Qwen3 0.6B with AVX-512 key packing and prefetch

[Method](README.md) · [Record digests and ratios](manifest.json) · [Score comparison](raw/kvlook86-live-check.json.gz) · [Console](raw/kvlook86-live-check.log)

A uses the original two-head helper. B packs two keys in the score reduction. C combines packing with key and value prefetch eight positions ahead. D uses prefetch alone. All four use the same grouped loop and b13171 partial reducer.

| Prefix | Output positions | FP32 values per arm | Linked to b13171 | Worker chunks per continuation |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 17 | 2,582,912 | 2,430,976 | 84 |
| 3,584 | 17 | 2,582,912 | 2,430,976 | 84 |

Each prefix includes the last prompt score and 16 continuation scores. The [earlier check](../raw/kvbench65-check-qwen3-0.6b.json.gz) supplies the independent continuation comparison at the same position and worker count.

[Timing record](raw/kvlook86-live-time.json.gz) · [Console](raw/kvlook86-live-time.log)

Each arm ran 24 times at each prefix. The time columns show median milliseconds per token. Paired is the median of the first arm’s duration divided by the second arm’s duration in each rotation. A ratio above one means the second arm finished sooner. Combined divides total durations. MAD is the median absolute deviation of the ratios. The last two columns split the median by which arm ran earlier.

## Elapsed time

| Prefix | First | Second | First ms | Second ms | Paired | Combined | Wins | MAD | First earlier | Second earlier |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | A | C | 37.070 | 33.272 | 1.0883× | 1.1102× | 16/24 | 0.0989 | 1.1251× | 1.0100× |
| 2,048 | A | D | 37.070 | 34.680 | 1.0722× | 1.0869× | 17/24 | 0.0944 | 1.0722× | 1.0894× |
| 2,048 | A | B | 37.070 | 35.938 | 1.0282× | 1.0420× | 15/24 | 0.0884 | 1.0398× | 1.0203× |
| 2,048 | B | C | 35.938 | 33.272 | 1.0700× | 1.0655× | 16/24 | 0.0886 | 1.0889× | 1.0571× |
| 2,048 | D | C | 34.680 | 33.272 | 1.0272× | 1.0214× | 16/24 | 0.0976 | 1.0344× | 1.0133× |
| 2,048 | B | D | 35.938 | 34.680 | 1.0094× | 1.0431× | 14/24 | 0.0693 | 1.0194× | 0.9887× |
| 3,584 | A | C | 48.831 | 43.406 | 1.1319× | 1.1292× | 17/24 | 0.1348 | 1.0764× | 1.1674× |
| 3,584 | A | D | 48.831 | 43.325 | 1.1360× | 1.1473× | 23/24 | 0.0596 | 1.1495× | 1.1329× |
| 3,584 | A | B | 48.831 | 43.614 | 1.1291× | 1.0798× | 19/24 | 0.0760 | 1.0946× | 1.1300× |
| 3,584 | B | C | 43.614 | 43.406 | 1.0331× | 1.0457× | 15/24 | 0.1255 | 1.0024× | 1.0780× |
| 3,584 | D | C | 43.325 | 43.406 | 0.9630× | 0.9842× | 8/24 | 0.0467 | 0.9508× | 0.9684× |
| 3,584 | B | D | 43.614 | 43.325 | 1.0416× | 1.0625× | 17/24 | 0.0642 | 1.0416× | 1.0478× |

## Process CPU time

| Prefix | First | Second | First ms | Second ms | Paired | Combined | Wins | MAD | First earlier | Second earlier |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | A | C | 110.678 | 99.304 | 1.0899× | 1.1104× | 16/24 | 0.0984 | 1.1254× | 1.0094× |
| 2,048 | A | D | 110.678 | 103.583 | 1.0750× | 1.0867× | 17/24 | 0.0927 | 1.0750× | 1.0910× |
| 2,048 | A | B | 110.678 | 107.139 | 1.0303× | 1.0426× | 15/24 | 0.0884 | 1.0416× | 1.0200× |
| 2,048 | B | C | 107.139 | 99.304 | 1.0688× | 1.0650× | 16/24 | 0.0893 | 1.0878× | 1.0571× |
| 2,048 | D | C | 103.583 | 99.304 | 1.0277× | 1.0218× | 16/24 | 0.0954 | 1.0322× | 1.0136× |
| 2,048 | B | D | 107.139 | 103.583 | 1.0095× | 1.0423× | 13/24 | 0.0692 | 1.0206× | 0.9882× |
| 3,584 | A | C | 145.510 | 129.285 | 1.1319× | 1.1296× | 17/24 | 0.1324 | 1.0764× | 1.1677× |
| 3,584 | A | D | 145.510 | 129.431 | 1.1356× | 1.1471× | 23/24 | 0.0622 | 1.1500× | 1.1339× |
| 3,584 | A | B | 145.510 | 130.300 | 1.1272× | 1.0799× | 19/24 | 0.0740 | 1.0960× | 1.1272× |
| 3,584 | B | C | 130.300 | 129.285 | 1.0327× | 1.0460× | 15/24 | 0.1238 | 1.0020× | 1.0756× |
| 3,584 | D | C | 129.431 | 129.285 | 0.9622× | 0.9847× | 8/24 | 0.0449 | 0.9501× | 0.9680× |
| 3,584 | B | D | 130.300 | 129.431 | 1.0405× | 1.0622× | 17/24 | 0.0641 | 1.0405× | 1.0472× |

These intervals cover synchronized single-token graphs in a shared model context. They exclude prompt processing and server overhead.
