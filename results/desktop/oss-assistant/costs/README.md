# What the assistant cost on each decision

Each of six GPT-OSS prompts ran twice after warmup, with direct and assisted decoding in opposite orders. One process handled both passes. Each assisted step either proposed a token that matched, proposed one that missed, or offered nothing. This [supplement](../README.md#integrated-timing) compares the same delivered positions in direct and assisted decoding, including work spent checking rejected guesses.

## Where time went

| Outcome | Calls | Committed IDs | Mean direct ms | Mean assisted target ms | Target saved ms | Assistant ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hit | 94 | 188 | 162.03 | 127.24 | +3,270.2 | 613.0 |
| Miss | 32 | 32 | 75.48 | 125.78 | -1,609.6 | 230.2 |
| No offer | 600 | 600 | 84.14 | 83.18 | +575.4 | 2,571.0 |

A hit commits two IDs, so its direct time includes two consecutive calls. A miss commits just the correction and still scores a second, rejected history. No-offer groups make one target call. Mean times in the table include only the target work. The final two columns are sums over both passes.

The 94 hits saved 3.270 s of target work. The 32 misses cost 1.610 s. The assistant used **3.425 s**, including 10.7 ms for 12 resets. Of that total, 2.571 s (75.1%) accrued on steps without an offer.

Across both passes the assisted runs took 1.189 s longer after the first token. First-token time moved the other way by 0.251 s, leaving an overall cost of 0.938 s on these 12 comparisons.

## Steps without an offer

| Screen at the same prefix | Groups | Integrated assistant ms |
| --- | ---: | ---: |
| First margin below 3 | 400 | 2,551.911 |
| No compatible ID after the margin check | 2 | 18.255 |
| No screen rollout | 192 | 0.824 |
| One output position remaining | 6 | 0.014 |

The [screen](../raw/screen.json) records the difference between the two largest logits on each first draft prediction. The [timed driver](../integrated.cpp) records actual assistant time for the group. Aligning them shows that almost all no-offer assistant time coincided with margins below 3. The timer includes prefix catch-up, tokenization and bookkeeping. The margin is known only after running the assistant. These costs cannot simply be removed while keeping all the same hits.

## Reconciliation by prompt and pass

All time columns below are signed milliseconds saved by the assisted run. The three target columns plus assistant and other bookkeeping give the decode difference. Adding the first-ID difference gives the whole reply difference. Totals use unrounded microseconds.

| Pass / prompt | Hits | Misses | No offer | Hit target | Miss target | No-offer target | Assistant | Other | Decode | First ID | Whole reply |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 / database | 3 | 0 | 57 | +209.126 | +0.000 | +510.413 | -161.903 | -0.028 | +557.608 | +124.707 | +682.315 |
| 1 / merge | 6 | 9 | 74 | +261.298 | -405.195 | -947.761 | -590.892 | -0.030 | -1,682.580 | -76.668 | -1,759.248 |
| 1 / bread | 11 | 0 | 41 | +559.268 | +0.000 | -39.293 | -376.101 | -0.033 | +143.841 | -84.320 | +59.521 |
| 1 / weather | 13 | 0 | 37 | +566.065 | +0.000 | -283.588 | -278.502 | -0.028 | +3.947 | +74.078 | +78.025 |
| 1 / parity | 0 | 0 | 63 | +0.000 | +0.000 | +228.486 | -44.983 | -0.023 | +183.480 | +179.460 | +362.940 |
| 1 / words | 14 | 7 | 28 | +194.101 | -362.470 | -185.421 | -304.912 | -0.024 | -658.726 | -4.194 | -662.920 |
| 2 / database | 3 | 0 | 57 | +140.076 | +0.000 | +1,094.851 | -131.055 | -0.034 | +1,103.838 | -37.701 | +1,066.137 |
| 2 / merge | 6 | 9 | 74 | +157.873 | -400.682 | +23.001 | -575.186 | -0.062 | -795.056 | +92.682 | -702.374 |
| 2 / bread | 11 | 0 | 41 | +692.760 | +0.000 | +365.032 | -296.699 | -0.020 | +761.073 | -37.880 | +723.193 |
| 2 / weather | 13 | 0 | 37 | +215.557 | +0.000 | -137.810 | -286.356 | -0.025 | -208.634 | -49.017 | -257.651 |
| 2 / parity | 0 | 0 | 63 | +0.000 | +0.000 | +372.391 | -47.116 | -0.033 | +325.242 | +107.426 | +432.668 |
| 2 / words | 14 | 7 | 28 | +274.077 | -441.239 | -424.913 | -331.315 | +0.014 | -923.376 | -37.647 | -961.023 |
| Pass 1 | 47 | 16 | 300 | +1,789.858 | -767.665 | -717.164 | -1,757.293 | -0.166 | -1,452.430 | +213.063 | -1,239.367 |
| Pass 2 | 47 | 16 | 300 | +1,480.343 | -841.921 | +1,292.552 | -1,667.727 | -0.160 | +263.087 | +37.863 | +300.950 |
| Both | 94 | 32 | 600 | +3,270.201 | -1,609.586 | +575.388 | -3,425.020 | -0.326 | -1,189.343 | +250.926 | -938.417 |

The two passes move in opposite directions. On parity the assistant offered no IDs in either pass, yet both assisted decodes finished sooner. The measured differences include changes in singleton target time and first-ID latency. Treat these figures as accounting for this run. A new skip policy would need a fresh comparison on held-out prompts.

## Verify offline

Run these commands from this directory with Python 3.11 or newer.

~~~sh
python3 -BS attribution.py
python3 -BS test_attribution.py
~~~

The [checker](attribution.py) verifies the original hashes, runs the [integrated audit](../integrated.py), and independently compares all committed winners against the [HTTP control](../raw/control.json) and direct calls. Every scored ID, including rejected columns, must match the [proof](../raw/proof.json). Only measured passes 1 and 2 from [time.json](../raw/time.json) enter these tables. The final sums must agree with the [original accounting](../report.py) at every prompt in each pass.
