# Width-two verification settings

Each row replays the same 64 continuation IDs in 32 groups following 32 prefix IDs. The comparison uses complete 201,088-value score rows, next-token winners and 32 expert counts per layer. Every reported run uses three CPU threads.

| Setting | Mask | Custom F32 allowed | Changed prefix layers | Exact match |
| --- | ---: | --- | ---: | --- |
| f32 | 2 | yes | 0 | singleton |
| without-f32 | 13 | yes | 0 | ordinary |
| quant | 1 | yes | 0 | ordinary |
| bf16 | 4 | yes | 0 | ordinary |
| attention | 8 | yes | 0 | ordinary |
| f32-disabled | 2 | no | 0 | ordinary |

An exact match includes all score rows, IDs and expert multiplicities. The singleton comparison combines the two aligned membership masks per layer. Ordinary uses the measured width-two control without ordered verification.

Positions below index the continuation from zero. Add 32 for absolute context positions. The first changed route is given as input pair / layer.

## Differences from singleton replay

| Setting | Changed rows | Changed IDs | Changed layer pairs | First route |
| --- | ---: | ---: | ---: | --- |
| f32 | 0 | 0 | 0 | — |
| without-f32 | 62 (first 2) | 2 (first 25) | 53 | 8–9 / 17 |
| quant | 62 (first 2) | 2 (first 25) | 53 | 8–9 / 17 |
| bf16 | 62 (first 2) | 2 (first 25) | 53 | 8–9 / 17 |
| attention | 62 (first 2) | 2 (first 25) | 53 | 8–9 / 17 |
| f32-disabled | 62 (first 2) | 2 (first 25) | 53 | 8–9 / 17 |

## Differences from ordinary width two

| Setting | Changed rows | Changed IDs | Changed layer pairs | First route |
| --- | ---: | ---: | ---: | --- |
| f32 | 62 (first 2) | 2 (first 25) | 53 | 8–9 / 17 |
| without-f32 | 0 | 0 | 0 | — |
| quant | 0 | 0 | 0 | — |
| bf16 | 0 | 0 | 0 | — |
| attention | 0 | 0 | 0 | — |
| f32-disabled | 0 | 0 | 0 | — |

## First observed route changes from singleton

The final column lists each changed expert and its count before and after the change. Order within a four-expert selection is unavailable.

| Setting | Input pair / layer / expert (counts) |
| --- | --- |
| f32 | — |
| without-f32 | 8–9 / 17 / 14 (0→1), 21 (2→1) |
| quant | 8–9 / 17 / 14 (0→1), 21 (2→1) |
| bf16 | 8–9 / 17 / 14 (0→1), 21 (2→1) |
| attention | 8–9 / 17 / 14 (0→1), 21 (2→1) |
| f32-disabled | 8–9 / 17 / 14 (0→1), 21 (2→1) |

## Locations within the ordinary width-two control

Each layer is visited once per input pair. Counts below refer to the original fixed history. Different next-token winners do not change later inputs.

| Layer | Changed pairs out of 32 |
| ---: | ---: |
| 0 | 0 |
| 1 | 0 |
| 2 | 0 |
| 3 | 0 |
| 4 | 0 |
| 5 | 0 |
| 6 | 1 |
| 7 | 1 |
| 8 | 1 |
| 9 | 2 |
| 10 | 2 |
| 11 | 1 |
| 12 | 5 |
| 13 | 1 |
| 14 | 1 |
| 15 | 3 |
| 16 | 1 |
| 17 | 4 |
| 18 | 6 |
| 19 | 4 |
| 20 | 4 |
| 21 | 5 |
| 22 | 5 |
| 23 | 6 |
