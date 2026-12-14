# Draft vocabulary search


## Inkling 2 DSpark

The draft shares one recent candidate list across two projections. The first also scores the anchor. The other corrects each prediction based on the preceding token. The check uses the full scores as inputs to later operations. The target still verifies each guess against its complete vocabulary.

Across 167 blocks, the check compared 4,795,245 base scores from 835 columns and 3,836,196 Markov corrections from 668 columns. It found 0 bitwise differences. This test covers the retained rows only. A token outside the list can win the original draft, changing its proposals and the time to finish.


Timing runs disable the shadow comparison and use a fresh, uncached prompt each time. Times are medians in seconds. Speedup and ID agreement use the full draft as reference. An exact retained score does not imply that the shortlist contains every winner.

| Model | Head | Input → output | TTFT | End | Speedup | Accepted | Same output IDs |
|---|---|---|---:|---:|---:|---:|---:|
| inkling2 | full | 32 → 64 | 0.432 | 4.203 | 1.00× | 111/300 | 3/3 |
| inkling2 | full | copy → 64 | 0.909 | 2.968 | 1.00× | 147/156 | 3/3 |
| inkling2 | full | code → 64 | 0.440 | 2.629 | 1.00× | 144/180 | 3/3 |
| inkling2 | full | zh → 64 | 0.421 | 6.038 | 1.00× | 66/474 | 3/3 |
| inkling2 | full | ja → 64 | 0.418 | 6.803 | 1.00× | 51/531 | 3/3 |
| inkling2 | full | edit → 64 | 2.625 | 4.761 | 1.00× | 150/156 | 3/3 |
| inkling2 | recent | 32 → 64 | 0.431 | 4.440 | 0.95× | 99/348 | 3/3 |
| inkling2 | recent | copy → 64 | 0.960 | 2.880 | 1.03× | 147/156 | 3/3 |
| inkling2 | recent | code → 64 | 0.390 | 2.569 | 1.02× | 141/192 | 3/3 |
| inkling2 | recent | zh → 64 | 0.400 | 5.746 | 1.05× | 66/474 | 3/3 |
| inkling2 | recent | ja → 64 | 0.457 | 6.473 | 1.05× | 51/531 | 3/3 |
| inkling2 | recent | edit → 64 | 2.608 | 4.616 | 1.03× | 150/156 | 3/3 |
