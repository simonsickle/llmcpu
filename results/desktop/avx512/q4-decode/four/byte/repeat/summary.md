# Repeating the four-row Q4_K comparison

[Decision rule](README.md) · [First eight pairs](../summary.md)

Each repeat uses the original measured build. A uses the original four-row decoder. B uses byte dot products. Times are medians in milliseconds, summed over the two requests before pairing. Ratios divide A by B within pairs except for the ratio of sums. Values above one favor byte dots. Only the two new repeats count toward the decision.

## qwen2.5-1.5b

[Repeat 1](raw/q2-1.json.gz) · [Transcript](raw/q2-1.log.gz)

| Pairs | Work | Interval | A ms | B ms | Paired | B wins | AB | BA | Sums |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | total | First token | 1,596.19 | 1,600.61 | 1.0086× | 6/8 | 1.0086× | 1.0122× | 1.0166× |
| Original | total | Generation | 3,072.53 | 2,878.79 | 1.1107× | 5/8 | 1.0032× | 1.1469× | 1.0487× |
| Original | total | Complete | 4,724.24 | 4,479.79 | 1.0645× | 5/8 | 1.0035× | 1.0884× | 1.0374× |
| Original | cache | Generation | 1,249.27 | 1,209.29 | 1.0188× | 4/8 | 0.9543× | 1.0911× | 1.0256× |
| Original | cache | Complete | 1,550.80 | 1,501.53 | 1.0261× | 4/8 | 0.9649× | 1.0850× | 1.0232× |
| Original | brief | Generation | 1,847.52 | 1,658.22 | 1.0976× | 6/8 | 1.0070× | 1.1180× | 1.0662× |
| Original | brief | Complete | 3,170.33 | 3,024.83 | 1.0526× | 6/8 | 0.9956× | 1.0526× | 1.0448× |
| Repeat 1 | total | First token | 1,583.48 | 1,560.29 | 1.0058× | 5/8 | 1.0032× | 1.0104× | 1.0307× |
| Repeat 1 | total | Generation | 2,999.38 | 2,859.12 | 1.0367× | 5/8 | 1.0380× | 1.0367× | 1.0431× |
| Repeat 1 | total | Complete | 4,564.35 | 4,450.07 | 1.0442× | 6/8 | 1.0517× | 1.0254× | 1.0388× |
| Repeat 1 | cache | Generation | 1,269.77 | 1,240.78 | 0.9884× | 4/8 | 0.9884× | 1.0073× | 0.9878× |
| Repeat 1 | cache | Complete | 1,571.36 | 1,545.79 | 0.9973× | 4/8 | 0.9973× | 1.0091× | 0.9934× |
| Repeat 1 | brief | Generation | 1,819.94 | 1,658.09 | 1.0637× | 4/8 | 1.0630× | 1.1018× | 1.0846× |
| Repeat 1 | brief | Complete | 3,100.91 | 2,928.72 | 1.0801× | 5/8 | 1.0801× | 1.0518× | 1.0626× |
