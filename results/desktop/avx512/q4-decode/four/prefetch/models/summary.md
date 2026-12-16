# Q4_K prefetch on two mapped Qwen models

[Method](README.md) · [All pairs](captures.json) · [Native checks](native.log) · [Build](build.json)

The baseline and both hints matched their [previous full-vocabulary results](../../summary.md) on each CPU path, including the warm-up. Counts cover one setting. The marker columns count launches using four rows, T0 at two blocks or T1 at six blocks.

| Model | Check | Log | Prompt IDs | Output IDs | FP32 scores | Four rows | T0 at 2 | T1 at 6 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen2.5-1.5b | [AVX-512](raw/ahead198-q2-check.json.gz) | [Log](raw/ahead198-q2-check.log.gz) | 386 | 114 | 17,320,704 | 3/3 | 1/3 | 1/3 |
| qwen2.5-1.5b | [AVX2](raw/ahead198-q2-avx2.json.gz) | [Log](raw/ahead198-q2-avx2.log.gz) | 91 | 50 | 7,596,800 | 0/3 | 0/3 | 0/3 |
| qwen3-4b | [AVX-512](raw/ahead198-q3-check.json.gz) | [Log](raw/ahead198-q3-check.log.gz) | 323 | 114 | 17,320,704 | 3/3 | 1/3 | 1/3 |
| qwen3-4b | [AVX2](raw/ahead198-q3-avx2.json.gz) | [Log](raw/ahead198-q3-avx2.log.gz) | 49 | 50 | 7,596,800 | 0/3 | 0/3 | 0/3 |

## qwen2.5-1.5b on three workers

[Raw timings](raw/ahead198-q2-time.json.gz) · [Log](raw/ahead198-q2-time.log.gz)

Generation rates divide 110 by the median sum of the two first-to-last token intervals. Complete request times include both first-token waits and the end of each stream. Each setting used six fresh servers, with startup and warm-up excluded.

| Setting | Generation, tokens/s | First waits, ms | Complete requests, ms | Longest gap, ms |
| --- | ---: | ---: | ---: | ---: |
| x4 | 25.69 | 1,952.13 | 6,195.35 | 154.26 |
| t0_2 | 25.30 | 1,992.49 | 6,282.18 | 129.51 |
| t1_6 | 26.42 | 1,928.71 | 6,092.94 | 87.34 |

Each comparison divides A time by B time. A paired ratio above one favors B. Duration columns show separate medians. The paired column gives the median of six ratios. Order columns split those ratios by launch order. Overall divides the sums. A tie counts as zero wins.

| Workload | Interval | A | B | A ms | B ms | Paired | B wins | A first | B first | Overall |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both requests | Time to first token | x4 | t0_2 | 1,952.13 | 1,992.49 | 1.0091× | 3/6 | 1.0318× | 0.9818× | 0.9929× |
| Both requests | Time to first token | x4 | t1_6 | 1,952.13 | 1,928.71 | 1.0096× | 4/6 | 1.0137× | 0.9993× | 1.0136× |
| Both requests | Time to first token | t0_2 | t1_6 | 1,992.49 | 1,928.71 | 1.0259× | 4/6 | 1.0324× | 1.0193× | 1.0208× |
| Both requests | First to last token | x4 | t0_2 | 4,281.38 | 4,348.38 | 1.0558× | 4/6 | 1.0825× | 0.8779× | 0.9874× |
| Both requests | First to last token | x4 | t1_6 | 4,281.38 | 4,163.63 | 1.0764× | 4/6 | 0.9845× | 1.1317× | 1.0647× |
| Both requests | First to last token | t0_2 | t1_6 | 4,348.38 | 4,163.63 | 1.0071× | 3/6 | 1.2183× | 0.9567× | 1.0783× |
| Both requests | Complete request | x4 | t0_2 | 6,195.35 | 6,282.18 | 1.0411× | 4/6 | 1.0676× | 0.9080× | 0.9889× |
| Both requests | Complete request | x4 | t1_6 | 6,195.35 | 6,092.94 | 1.0436× | 4/6 | 0.9913× | 1.0990× | 1.0484× |
| Both requests | Complete request | t0_2 | t1_6 | 6,282.18 | 6,092.94 | 1.0032× | 3/6 | 1.1576× | 0.9770× | 1.0602× |
| Both requests | Server decode | x4 | t0_2 | 4,279.87 | 4,351.71 | 1.0566× | 4/6 | 1.0825× | 0.8762× | 0.9871× |
| Both requests | Server decode | x4 | t1_6 | 4,279.87 | 4,166.43 | 1.0759× | 4/6 | 0.9841× | 1.1308× | 1.0641× |
| Both requests | Server decode | t0_2 | t1_6 | 4,351.71 | 4,166.43 | 1.0061× | 3/6 | 1.2218× | 0.9548× | 1.0781× |
| Both requests | Longest token gap | x4 | t0_2 | 154.26 | 129.51 | 0.9412× | 3/6 | 1.0107× | 0.4210× | 0.8970× |
| Both requests | Longest token gap | x4 | t1_6 | 154.26 | 87.34 | 1.4092× | 4/6 | 0.9936× | 2.2587× | 1.5447× |
| Both requests | Longest token gap | t0_2 | t1_6 | 129.51 | 87.34 | 1.0846× | 4/6 | 2.5469× | 0.9262× | 1.7222× |
| CPU cache question | Time to first token | x4 | t0_2 | 363.30 | 374.20 | 0.9163× | 1/6 | 0.8924× | 0.9402× | 0.9693× |
| CPU cache question | Time to first token | x4 | t1_6 | 363.30 | 332.33 | 1.1455× | 4/6 | 0.9652× | 1.2808× | 1.1416× |
| CPU cache question | First to last token | x4 | t0_2 | 1,788.61 | 1,900.97 | 0.9593× | 1/6 | 0.9614× | 0.9210× | 0.9636× |
| CPU cache question | First to last token | x4 | t1_6 | 1,788.61 | 1,660.14 | 1.0848× | 5/6 | 1.0062× | 1.1365× | 1.1103× |
| CPU cache question | Complete request | x4 | t0_2 | 2,152.31 | 2,297.78 | 0.9478× | 1/6 | 0.9497× | 0.9243× | 0.9644× |
| CPU cache question | Complete request | x4 | t1_6 | 2,152.31 | 1,992.92 | 1.0974× | 4/6 | 0.9997× | 1.1590× | 1.1154× |
| CPU cache question | Server decode | x4 | t0_2 | 1,788.00 | 1,904.27 | 0.9589× | 1/6 | 0.9601× | 0.9185× | 0.9628× |
| CPU cache question | Server decode | x4 | t1_6 | 1,788.00 | 1,660.12 | 1.0878× | 5/6 | 1.0064× | 1.1366× | 1.1110× |
| CPU cache question | Longest token gap | x4 | t0_2 | 104.10 | 96.12 | 0.8289× | 2/6 | 0.8645× | 0.7933× | 1.0340× |
| CPU cache question | Longest token gap | x4 | t1_6 | 104.10 | 58.07 | 1.4476× | 4/6 | 0.8465× | 2.7323× | 1.6031× |
| Library newsletter | Time to first token | x4 | t0_2 | 1,599.86 | 1,610.98 | 1.0020× | 3/6 | 1.0491× | 0.9928× | 0.9986× |
| Library newsletter | Time to first token | x4 | t1_6 | 1,599.86 | 1,599.79 | 0.9863× | 3/6 | 1.0268× | 0.9434× | 0.9877× |
| Library newsletter | First to last token | x4 | t0_2 | 2,492.77 | 2,491.20 | 1.1102× | 4/6 | 1.1581× | 0.8497× | 1.0050× |
| Library newsletter | First to last token | x4 | t1_6 | 2,492.77 | 2,459.19 | 1.0150× | 3/6 | 0.9989× | 1.1132× | 1.0344× |
| Library newsletter | Complete request | x4 | t0_2 | 4,063.69 | 4,031.45 | 1.0662× | 4/6 | 1.1180× | 0.8995× | 1.0024× |
| Library newsletter | Complete request | x4 | t1_6 | 4,063.69 | 4,079.34 | 1.0070× | 4/6 | 0.9963× | 1.0365× | 1.0160× |
| Library newsletter | Server decode | x4 | t0_2 | 2,491.87 | 2,491.17 | 1.1115× | 4/6 | 1.1581× | 0.8485× | 1.0052× |
| Library newsletter | Server decode | x4 | t1_6 | 2,491.87 | 2,460.68 | 1.0148× | 4/6 | 1.0004× | 1.1097× | 1.0330× |
| Library newsletter | Longest token gap | x4 | t0_2 | 112.21 | 87.44 | 1.3623× | 4/6 | 2.1415× | 0.4210× | 0.8476× |
| Library newsletter | Longest token gap | x4 | t1_6 | 112.21 | 79.35 | 1.0329× | 3/6 | 0.9936× | 1.5874× | 1.3140× |

## qwen3-4b on three workers

[Raw timings](raw/ahead198-q3-time.json.gz) · [Log](raw/ahead198-q3-time.log.gz)

Generation rates divide 110 by the median sum of the two first-to-last token intervals. Complete request times include both first-token waits and the end of each stream. Each setting used six fresh servers, with startup and warm-up excluded.

| Setting | Generation, tokens/s | First waits, ms | Complete requests, ms | Longest gap, ms |
| --- | ---: | ---: | ---: | ---: |
| x4 | 11.14 | 4,589.90 | 14,448.04 | 236.01 |
| t0_2 | 11.03 | 4,807.45 | 14,763.42 | 244.25 |
| t1_6 | 11.21 | 4,951.78 | 14,593.80 | 190.40 |

Each comparison divides A time by B time. A paired ratio above one favors B. Duration columns show separate medians. The paired column gives the median of six ratios. Order columns split those ratios by launch order. Overall divides the sums. A tie counts as zero wins.

| Workload | Interval | A | B | A ms | B ms | Paired | B wins | A first | B first | Overall |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both requests | Time to first token | x4 | t0_2 | 4,589.90 | 4,807.45 | 0.9747× | 1/6 | 0.9021× | 0.9896× | 0.9730× |
| Both requests | Time to first token | x4 | t1_6 | 4,589.90 | 4,951.78 | 0.9793× | 2/6 | 1.0194× | 0.9305× | 0.9641× |
| Both requests | Time to first token | t0_2 | t1_6 | 4,807.45 | 4,951.78 | 0.9745× | 2/6 | 0.9403× | 0.9787× | 0.9908× |
| Both requests | First to last token | x4 | t0_2 | 9,875.79 | 9,975.63 | 0.9699× | 3/6 | 0.9384× | 1.0013× | 0.9905× |
| Both requests | First to last token | x4 | t1_6 | 9,875.79 | 9,813.90 | 1.0391× | 3/6 | 1.0925× | 0.9857× | 1.0328× |
| Both requests | First to last token | t0_2 | t1_6 | 9,975.63 | 9,813.90 | 1.0751× | 5/6 | 1.0613× | 1.1155× | 1.0427× |
| Both requests | Complete request | x4 | t0_2 | 14,448.04 | 14,763.42 | 0.9731× | 2/6 | 0.9578× | 0.9883× | 0.9848× |
| Both requests | Complete request | x4 | t1_6 | 14,448.04 | 14,593.80 | 1.0088× | 3/6 | 1.0481× | 0.9669× | 1.0097× |
| Both requests | Complete request | t0_2 | t1_6 | 14,763.42 | 14,593.80 | 1.0440× | 5/6 | 1.0308× | 1.0875× | 1.0253× |
| Both requests | Server decode | x4 | t0_2 | 9,881.92 | 9,979.99 | 0.9701× | 3/6 | 0.9387× | 1.0014× | 0.9910× |
| Both requests | Server decode | x4 | t1_6 | 9,881.92 | 9,814.89 | 1.0394× | 3/6 | 1.0925× | 0.9862× | 1.0329× |
| Both requests | Server decode | t0_2 | t1_6 | 9,979.99 | 9,814.89 | 1.0744× | 5/6 | 1.0596× | 1.1155× | 1.0423× |
| Both requests | Longest token gap | x4 | t0_2 | 236.01 | 244.25 | 1.1428× | 4/6 | 0.5671× | 1.3236× | 1.0109× |
| Both requests | Longest token gap | x4 | t1_6 | 236.01 | 190.40 | 1.1157× | 4/6 | 1.1287× | 1.1028× | 1.1214× |
| Both requests | Longest token gap | t0_2 | t1_6 | 244.25 | 190.40 | 1.0139× | 3/6 | 0.9522× | 1.0757× | 1.1093× |
| CPU cache question | Time to first token | x4 | t0_2 | 663.77 | 600.41 | 1.0704× | 4/6 | 1.0443× | 1.1386× | 1.0868× |
| CPU cache question | Time to first token | x4 | t1_6 | 663.77 | 621.50 | 1.0524× | 4/6 | 1.0049× | 1.1000× | 1.0578× |
| CPU cache question | First to last token | x4 | t0_2 | 4,078.71 | 4,118.35 | 1.0088× | 3/6 | 1.0323× | 0.9854× | 1.0000× |
| CPU cache question | First to last token | x4 | t1_6 | 4,078.71 | 4,144.71 | 1.1009× | 4/6 | 1.1664× | 1.0421× | 1.0405× |
| CPU cache question | Complete request | x4 | t0_2 | 4,725.09 | 4,713.80 | 1.0257× | 4/6 | 1.0220× | 1.0295× | 1.0108× |
| CPU cache question | Complete request | x4 | t1_6 | 4,725.09 | 4,776.84 | 1.0962× | 4/6 | 1.1426× | 1.0498× | 1.0429× |
| CPU cache question | Server decode | x4 | t0_2 | 4,080.48 | 4,118.39 | 1.0100× | 3/6 | 1.0332× | 0.9868× | 1.0008× |
| CPU cache question | Server decode | x4 | t1_6 | 4,080.48 | 4,144.65 | 1.1009× | 4/6 | 1.1661× | 1.0422× | 1.0405× |
| CPU cache question | Longest token gap | x4 | t0_2 | 203.70 | 244.25 | 1.1428× | 4/6 | 0.5671× | 1.5261× | 0.9729× |
| CPU cache question | Longest token gap | x4 | t1_6 | 203.70 | 187.48 | 1.0876× | 4/6 | 0.8448× | 1.1521× | 1.0954× |
| Library newsletter | Time to first token | x4 | t0_2 | 3,989.70 | 4,187.31 | 0.9388× | 2/6 | 0.8835× | 0.9702× | 0.9565× |
| Library newsletter | Time to first token | x4 | t1_6 | 3,989.70 | 4,328.45 | 0.9624× | 2/6 | 1.0074× | 0.9228× | 0.9502× |
| Library newsletter | First to last token | x4 | t0_2 | 5,668.03 | 5,979.51 | 0.9415× | 2/6 | 0.9147× | 0.9423× | 0.9837× |
| Library newsletter | First to last token | x4 | t1_6 | 5,668.03 | 5,497.46 | 1.0314× | 5/6 | 1.0195× | 1.0748× | 1.0273× |
| Library newsletter | Complete request | x4 | t0_2 | 9,574.34 | 10,175.53 | 0.9615× | 2/6 | 0.9289× | 0.9697× | 0.9723× |
| Library newsletter | Complete request | x4 | t1_6 | 9,574.34 | 9,576.30 | 1.0106× | 5/6 | 1.0142× | 1.0043× | 0.9939× |
| Library newsletter | Server decode | x4 | t0_2 | 5,672.68 | 5,983.41 | 0.9422× | 2/6 | 0.9151× | 0.9424× | 0.9839× |
| Library newsletter | Server decode | x4 | t1_6 | 5,672.68 | 5,497.43 | 1.0312× | 5/6 | 1.0194× | 1.0755× | 1.0274× |
| Library newsletter | Longest token gap | x4 | t0_2 | 128.47 | 150.88 | 1.0063× | 3/6 | 0.5898× | 1.1201× | 0.9145× |
| Library newsletter | Longest token gap | x4 | t1_6 | 128.47 | 124.87 | 1.0377× | 3/6 | 1.1287× | 0.4226× | 0.8830× |
