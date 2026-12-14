# Draft vocabulary search


## Inkling 2 DSpark

The draft shares one recent candidate list across two projections. The first also scores the anchor. The other corrects each prediction based on the preceding token. The check uses the full scores as inputs to later operations. The target still verifies each guess against its complete vocabulary.

Across 167 blocks, the check compared 4,795,245 base scores from 835 columns and 3,836,196 Markov corrections from 668 columns. It found 0 bitwise differences. This test covers the retained rows only. A token outside the list can win the original draft, changing its proposals and the time to finish.

The base projection verified five inputs with the original row-major reduction. The [kernel notes](matrix-methods.md#reusing-the-list-inside-a-block-predictor) explain why the two shapes round in a different order.
