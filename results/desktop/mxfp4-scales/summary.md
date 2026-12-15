# MXFP4 scale coverage on GPT-OSS 20B

[Method and replay](README.md) · [Pilot](raw/pilot.json) · [All experts](raw/refine.json)

A failing tile contains at least one scale outside the inclusive interval. The break-even column assumes a complete provisional computation followed by an ordinary four-row replay on failure. These thresholds do not measure throughput.

| Sample | Exponents | Failed scales | Failed tiles | Tile miss rate | Break-even |
| --- | ---: | ---: | ---: | ---: | ---: |
| pilot | 96–127 | 15,408 / 207,360 | 77 / 576 | 13.368% | 1.154309× |
| pilot | 112–127 | 15,408 / 207,360 | 77 / 576 | 13.368% | 1.154309× |
| pilot | 116–131 | 1 / 207,360 | 1 / 576 | 0.174% | 1.001739× |
| pilot | 112–143 | 0 / 207,360 | 0 / 576 | 0.000% | 1.000000× |
| refine | 96–127 | 62,257 / 829,440 | 296 / 2,304 | 12.847% | 1.147410× |
| refine | 112–127 | 62,257 / 829,440 | 296 / 2,304 | 12.847% | 1.147410× |
| refine | 116–131 | 25 / 829,440 | 7 / 2,304 | 0.304% | 1.003047× |
| refine | 112–143 | 0 / 829,440 | 0 / 2,304 | 0.000% | 1.000000× |

## Failed tiles by projection

| Sample | Role | Observed range | Tiles | 112–127 | 116–131 | 112–143 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| pilot | gate | 116–124 | 192 | 0 | 0 | 0 |
| pilot | up | 118–125 | 192 | 0 | 0 | 0 |
| pilot | down | 118–132 | 192 | 77 | 1 | 0 |
| refine | gate | 116–125 | 768 | 0 | 0 | 0 |
| refine | up | 118–125 | 768 | 0 | 0 | 0 |
| refine | down | 118–134 | 768 | 296 | 7 | 0 |

The two schedules sampled distinct tiles. Each selected expert contributes one tile per projection in the larger sample. Frequencies can differ when the router chooses specific experts on real prompts.
