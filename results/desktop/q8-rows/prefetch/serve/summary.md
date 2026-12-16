# Q8_0 prefetch on Qwen3 0.6B with three CPU workers

[Method](README.md) · [All ratios](captures.json) · [Native checks](native.log) · [Build](build.json)

All four settings matched on prompt and output IDs, answer text and vocabulary score digests within each check. Counts include the arithmetic warm-up and describe one setting. The last three columns count servers reporting a repacked buffer, the Q8_0 matrix-vector kernel or one of the three experimental loops.

| Weight option | Check | Log | Prompt IDs | Generated IDs | FP32 scores | Repacked | Q8_0 | Experimental |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mapped | [Automatic](raw/hint206-mapped-check.json.gz) | [Log](raw/hint206-mapped-check.log.gz) | 335 | 130 | 19,751,680 | 0/4 | 4/4 | 3/4 |
| repack | [Automatic](raw/hint206-repack-check.json.gz) | [Log](raw/hint206-repack-check.log.gz) | 335 | 130 | 19,751,680 | 0/4 | 4/4 | 3/4 |
| mapped | [AVX2](raw/hint206-mapped-avx2.json.gz) | [Log](raw/hint206-mapped-avx2.log.gz) | 335 | 130 | 19,751,680 | 0/4 | 4/4 | 0/4 |
| repack | [AVX2](raw/hint206-repack-avx2.json.gz) | [Log](raw/hint206-repack-avx2.log.gz) | 335 | 130 | 19,751,680 | 0/4 | 4/4 | 0/4 |

## Weight option mapped

[Raw timings](raw/hint206-mapped-time.json.gz) · [Log](raw/hint206-mapped-time.log.gz)

All three experimental settings reported their requested loops. Each timed answer reproduced the automatic score check. Times are medians in milliseconds. Rates count tokens after the first, divided by the median first-to-last duration. Each total adds both durations within a round before taking the median.

| Workload | Setting | First to last | Complete | First token | Server prompt | Server decode | Tokens/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both requests | plain | 2,990.24 | 4,171.96 | 1,176.16 | 1,173.97 | 2,990.22 | 36.79 |
| Both requests | unroll | 3,028.62 | 4,069.46 | 1,126.32 | 1,122.64 | 3,015.20 | 36.32 |
| Both requests | t0_8 | 3,061.73 | 4,233.36 | 1,169.48 | 1,165.88 | 3,062.79 | 35.93 |
| Both requests | t1_16 | 2,968.08 | 4,097.58 | 1,145.80 | 1,143.99 | 2,975.10 | 37.06 |
| CPU cache question | plain | 1,102.89 | 1,248.46 | 135.78 | 134.96 | 1,102.89 | 42.62 |
| CPU cache question | unroll | 1,184.48 | 1,344.09 | 141.85 | 140.50 | 1,184.27 | 39.68 |
| CPU cache question | t0_8 | 1,137.35 | 1,277.79 | 140.89 | 139.97 | 1,137.08 | 41.32 |
| CPU cache question | t1_16 | 1,136.39 | 1,265.37 | 135.50 | 134.44 | 1,136.39 | 41.36 |
| Library newsletter | plain | 1,847.93 | 2,882.10 | 1,037.23 | 1,036.20 | 1,850.21 | 34.09 |
| Library newsletter | unroll | 1,844.11 | 2,767.94 | 970.14 | 969.13 | 1,844.13 | 34.16 |
| Library newsletter | t0_8 | 1,908.05 | 2,935.37 | 1,021.49 | 1,019.64 | 1,909.13 | 33.02 |
| Library newsletter | t1_16 | 1,810.76 | 2,843.38 | 1,005.89 | 999.15 | 1,812.30 | 34.79 |

### Both requests combined

Paired is the median of eight left/right duration ratios. Above one favors the right setting. Order columns show the median of four ratios per order. Overall divides the sums. Ties count as zero wins.

| Interval | Left | Right | Paired | Right wins | Left first | Right first | Overall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| First to last token | plain | unroll | 0.9501× | 3/8 | 1.0174× | 0.8992× | 0.9697× |
| First to last token | plain | t0_8 | 1.0252× | 5/8 | 1.0859× | 0.9046× | 0.9800× |
| First to last token | plain | t1_16 | 0.9773× | 3/8 | 1.0399× | 0.9560× | 1.0083× |
| First to last token | unroll | t0_8 | 1.0335× | 5/8 | 1.0335× | 0.9910× | 1.0106× |
| First to last token | unroll | t1_16 | 0.9865× | 3/8 | 1.0243× | 0.9812× | 1.0398× |
| First to last token | t0_8 | t1_16 | 0.9922× | 4/8 | 1.0695× | 0.9729× | 1.0288× |
| Complete request | plain | unroll | 0.9730× | 3/8 | 1.0190× | 0.9466× | 1.0010× |
| Complete request | plain | t0_8 | 1.0392× | 6/8 | 1.0908× | 0.9289× | 0.9998× |
| Complete request | plain | t1_16 | 0.9840× | 3/8 | 1.0352× | 0.9670× | 1.0177× |
| Complete request | unroll | t0_8 | 1.0114× | 4/8 | 1.0322× | 0.9979× | 0.9988× |
| Complete request | unroll | t1_16 | 0.9825× | 3/8 | 0.9822× | 0.9825× | 1.0168× |
| Complete request | t0_8 | t1_16 | 0.9983× | 4/8 | 1.0591× | 0.9841× | 1.0180× |
| Time to first token | plain | unroll | 1.0656× | 6/8 | 1.0787× | 1.0452× | 1.0897× |
| Time to first token | plain | t0_8 | 1.0642× | 5/8 | 1.1227× | 1.0007× | 1.0537× |
| Time to first token | plain | t1_16 | 1.0215× | 7/8 | 1.0252× | 1.0124× | 1.0431× |
| Time to first token | unroll | t0_8 | 0.9548× | 2/8 | 0.9080× | 0.9871× | 0.9669× |
| Time to first token | unroll | t1_16 | 0.9748× | 1/8 | 0.9136× | 0.9857× | 0.9572× |
| Time to first token | t0_8 | t1_16 | 0.9876× | 3/8 | 1.0221× | 0.9876× | 0.9900× |
| Server prompt | plain | unroll | 1.0651× | 6/8 | 1.0763× | 1.0416× | 1.0879× |
| Server prompt | plain | t0_8 | 1.0641× | 5/8 | 1.1213× | 1.0018× | 1.0524× |
| Server prompt | plain | t1_16 | 1.0220× | 7/8 | 1.0246× | 1.0134× | 1.0433× |
| Server prompt | unroll | t0_8 | 0.9555× | 2/8 | 0.9082× | 0.9881× | 0.9673× |
| Server prompt | unroll | t1_16 | 0.9773× | 2/8 | 0.9137× | 0.9925× | 0.9589× |
| Server prompt | t0_8 | t1_16 | 0.9890× | 3/8 | 1.0215× | 0.9890× | 0.9914× |
| Server decode | plain | unroll | 0.9561× | 3/8 | 1.0174× | 0.9060× | 0.9716× |
| Server decode | plain | t0_8 | 1.0263× | 5/8 | 1.0858× | 0.9043× | 0.9806× |
| Server decode | plain | t1_16 | 0.9762× | 3/8 | 1.0398× | 0.9549× | 1.0082× |
| Server decode | unroll | t0_8 | 1.0334× | 5/8 | 1.0334× | 0.9907× | 1.0093× |
| Server decode | unroll | t1_16 | 0.9837× | 3/8 | 1.0237× | 0.9740× | 1.0377× |
| Server decode | t0_8 | t1_16 | 0.9923× | 4/8 | 1.0677× | 0.9720× | 1.0281× |

<details>
<summary>CPU cache question comparisons</summary>

| Interval | Left | Right | Paired | Right wins | Left first | Right first | Overall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| First to last token | plain | unroll | 0.9554× | 3/8 | 1.0658× | 0.8243× | 0.9539× |
| First to last token | plain | t0_8 | 1.0188× | 4/8 | 1.0891× | 0.9641× | 1.0228× |
| First to last token | plain | t1_16 | 0.9491× | 2/8 | 1.1167× | 0.8907× | 0.9885× |
| First to last token | unroll | t0_8 | 1.0556× | 6/8 | 1.2105× | 1.0162× | 1.0722× |
| First to last token | unroll | t1_16 | 1.0341× | 5/8 | 1.0600× | 0.9192× | 1.0363× |
| First to last token | t0_8 | t1_16 | 0.9166× | 3/8 | 0.9316× | 0.8883× | 0.9665× |
| Complete request | plain | unroll | 0.9844× | 4/8 | 1.0698× | 0.8298× | 0.9528× |
| Complete request | plain | t0_8 | 1.0294× | 6/8 | 1.0756× | 0.9567× | 1.0166× |
| Complete request | plain | t1_16 | 0.9664× | 2/8 | 1.1180× | 0.8815× | 0.9878× |
| Complete request | unroll | t0_8 | 1.0817× | 5/8 | 1.1633× | 1.0332× | 1.0669× |
| Complete request | unroll | t1_16 | 1.0328× | 5/8 | 1.0527× | 0.9187× | 1.0367× |
| Complete request | t0_8 | t1_16 | 0.9235× | 3/8 | 0.9434× | 0.9008× | 0.9718× |
| Time to first token | plain | unroll | 0.9642× | 3/8 | 1.2228× | 0.9115× | 0.9474× |
| Time to first token | plain | t0_8 | 1.0071× | 4/8 | 1.0725× | 0.8604× | 0.9688× |
| Time to first token | plain | t1_16 | 0.9893× | 4/8 | 1.0208× | 0.9433× | 0.9876× |
| Time to first token | unroll | t0_8 | 0.9575× | 4/8 | 0.8770× | 1.0607× | 1.0225× |
| Time to first token | unroll | t1_16 | 1.0411× | 5/8 | 1.0054× | 1.0685× | 1.0424× |
| Time to first token | t0_8 | t1_16 | 1.0499× | 5/8 | 1.0705× | 1.0499× | 1.0195× |
| Server prompt | plain | unroll | 0.9669× | 3/8 | 1.2196× | 0.9057× | 0.9476× |
| Server prompt | plain | t0_8 | 1.0076× | 4/8 | 1.0683× | 0.8627× | 0.9725× |
| Server prompt | plain | t1_16 | 0.9891× | 4/8 | 1.0195× | 0.9495× | 0.9891× |
| Server prompt | unroll | t0_8 | 0.9703× | 4/8 | 0.8760× | 1.0674× | 1.0263× |
| Server prompt | unroll | t1_16 | 1.0390× | 5/8 | 1.0051× | 1.0651× | 1.0438× |
| Server prompt | t0_8 | t1_16 | 1.0388× | 5/8 | 1.0674× | 1.0388× | 1.0170× |
| Server decode | plain | unroll | 0.9553× | 3/8 | 1.0659× | 0.8244× | 0.9539× |
| Server decode | plain | t0_8 | 1.0189× | 4/8 | 1.0890× | 0.9642× | 1.0225× |
| Server decode | plain | t1_16 | 0.9491× | 2/8 | 1.1167× | 0.8893× | 0.9881× |
| Server decode | unroll | t0_8 | 1.0559× | 6/8 | 1.2104× | 1.0161× | 1.0719× |
| Server decode | unroll | t1_16 | 1.0341× | 5/8 | 1.0600× | 0.9179× | 1.0358× |
| Server decode | t0_8 | t1_16 | 0.9165× | 2/8 | 0.9314× | 0.8872× | 0.9663× |

</details>

<details>
<summary>Library newsletter comparisons</summary>

| Interval | Left | Right | Paired | Right wins | Left first | Right first | Overall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| First to last token | plain | unroll | 0.9597× | 4/8 | 0.9919× | 0.9571× | 0.9796× |
| First to last token | plain | t0_8 | 0.9965× | 4/8 | 1.0476× | 0.8513× | 0.9556× |
| First to last token | plain | t1_16 | 0.9978× | 4/8 | 0.9668× | 1.0029× | 1.0208× |
| First to last token | unroll | t0_8 | 1.0024× | 4/8 | 1.0024× | 1.0213× | 0.9755× |
| First to last token | unroll | t1_16 | 1.0049× | 4/8 | 1.0049× | 1.0331× | 1.0420× |
| First to last token | t0_8 | t1_16 | 1.0065× | 4/8 | 1.1298× | 0.9704× | 1.0682× |
| Complete request | plain | unroll | 1.0191× | 5/8 | 1.0066× | 1.0191× | 1.0236× |
| Complete request | plain | t0_8 | 1.0053× | 6/8 | 1.0820× | 0.9157× | 0.9926× |
| Complete request | plain | t1_16 | 1.0030× | 4/8 | 0.9844× | 1.0129× | 1.0314× |
| Complete request | unroll | t0_8 | 0.9851× | 4/8 | 0.9803× | 1.0194× | 0.9697× |
| Complete request | unroll | t1_16 | 0.9705× | 3/8 | 0.9555× | 1.0298× | 1.0077× |
| Complete request | t0_8 | t1_16 | 1.0100× | 5/8 | 1.0862× | 0.9963× | 1.0391× |
| Time to first token | plain | unroll | 1.0961× | 7/8 | 1.0574× | 1.1208× | 1.1120× |
| Time to first token | plain | t0_8 | 1.0509× | 7/8 | 1.1187× | 1.0186× | 1.0661× |
| Time to first token | plain | t1_16 | 1.0290× | 8/8 | 1.0290× | 1.0317× | 1.0510× |
| Time to first token | unroll | t0_8 | 0.9473× | 2/8 | 0.9047× | 0.9913× | 0.9588× |
| Time to first token | unroll | t1_16 | 0.9485× | 2/8 | 0.9084× | 0.9950× | 0.9452× |
| Time to first token | t0_8 | t1_16 | 1.0076× | 4/8 | 1.0076× | 1.0103× | 0.9858× |
| Server prompt | plain | unroll | 1.0941× | 7/8 | 1.0553× | 1.1147× | 1.1097× |
| Server prompt | plain | t0_8 | 1.0497× | 7/8 | 1.1162× | 1.0195× | 1.0639× |
| Server prompt | plain | t1_16 | 1.0284× | 8/8 | 1.0284× | 1.0333× | 1.0509× |
| Server prompt | unroll | t0_8 | 0.9468× | 2/8 | 0.9037× | 0.9907× | 0.9588× |
| Server prompt | unroll | t1_16 | 0.9487× | 2/8 | 0.9085× | 0.9955× | 0.9470× |
| Server prompt | t0_8 | t1_16 | 1.0071× | 4/8 | 1.0071× | 1.0125× | 0.9878× |
| Server decode | plain | unroll | 0.9706× | 4/8 | 0.9919× | 0.9693× | 0.9827× |
| Server decode | plain | t0_8 | 0.9960× | 4/8 | 1.0486× | 0.8526× | 0.9567× |
| Server decode | plain | t1_16 | 0.9976× | 4/8 | 0.9673× | 1.0020× | 1.0209× |
| Server decode | unroll | t0_8 | 1.0025× | 4/8 | 1.0025× | 1.0209× | 0.9736× |
| Server decode | unroll | t1_16 | 1.0040× | 4/8 | 1.0040× | 1.0264× | 1.0389× |
| Server decode | t0_8 | t1_16 | 1.0062× | 4/8 | 1.1300× | 0.9697× | 1.0671× |

</details>

## Weight option repack

[Raw timings](raw/hint206-repack-time.json.gz) · [Log](raw/hint206-repack-time.log.gz)

All three experimental settings reported their requested loops. Each timed answer reproduced the automatic score check. Times are medians in milliseconds. Rates count tokens after the first, divided by the median first-to-last duration. Each total adds both durations within a round before taking the median.

| Workload | Setting | First to last | Complete | First token | Server prompt | Server decode | Tokens/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both requests | plain | 3,030.93 | 4,196.76 | 1,176.27 | 1,174.64 | 3,030.96 | 36.29 |
| Both requests | unroll | 3,046.81 | 4,217.80 | 1,160.18 | 1,155.33 | 3,047.74 | 36.10 |
| Both requests | t0_8 | 2,888.81 | 4,018.96 | 1,133.57 | 1,131.37 | 2,893.24 | 38.08 |
| Both requests | t1_16 | 2,797.26 | 3,850.58 | 1,094.94 | 1,092.31 | 2,798.45 | 39.32 |
| CPU cache question | plain | 1,162.26 | 1,305.75 | 139.51 | 138.23 | 1,162.25 | 40.44 |
| CPU cache question | unroll | 1,127.08 | 1,252.78 | 141.21 | 137.95 | 1,127.32 | 41.70 |
| CPU cache question | t0_8 | 1,175.48 | 1,317.11 | 132.75 | 132.07 | 1,177.52 | 39.98 |
| CPU cache question | t1_16 | 1,168.44 | 1,304.24 | 132.05 | 130.53 | 1,168.46 | 40.22 |
| Library newsletter | plain | 1,891.61 | 2,917.08 | 1,036.38 | 1,034.44 | 1,892.76 | 33.30 |
| Library newsletter | unroll | 1,919.73 | 2,948.39 | 1,024.18 | 1,022.42 | 1,920.42 | 32.82 |
| Library newsletter | t0_8 | 1,781.21 | 2,796.04 | 998.87 | 997.84 | 1,787.49 | 35.37 |
| Library newsletter | t1_16 | 1,683.90 | 2,523.22 | 977.30 | 975.48 | 1,684.05 | 37.41 |

### Both requests combined

Paired is the median of eight left/right duration ratios. Above one favors the right setting. Order columns show the median of four ratios per order. Overall divides the sums. Ties count as zero wins.

| Interval | Left | Right | Paired | Right wins | Left first | Right first | Overall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| First to last token | plain | unroll | 1.0208× | 4/8 | 1.0208× | 1.0146× | 1.0214× |
| First to last token | plain | t0_8 | 1.0526× | 7/8 | 1.0332× | 1.0645× | 1.0424× |
| First to last token | plain | t1_16 | 1.1107× | 7/8 | 1.1030× | 1.2212× | 1.0910× |
| First to last token | unroll | t0_8 | 1.0267× | 6/8 | 1.0267× | 1.0312× | 1.0206× |
| First to last token | unroll | t1_16 | 1.0813× | 6/8 | 1.0813× | 1.0864× | 1.0681× |
| First to last token | t0_8 | t1_16 | 1.1033× | 6/8 | 1.1444× | 1.0574× | 1.0466× |
| Complete request | plain | unroll | 1.0288× | 5/8 | 1.0288× | 1.0155× | 1.0281× |
| Complete request | plain | t0_8 | 1.0482× | 7/8 | 1.0482× | 1.0613× | 1.0474× |
| Complete request | plain | t1_16 | 1.1445× | 7/8 | 1.1195× | 1.1744× | 1.0922× |
| Complete request | unroll | t0_8 | 1.0265× | 6/8 | 1.0265× | 1.0165× | 1.0188× |
| Complete request | unroll | t1_16 | 1.1218× | 5/8 | 1.1218× | 1.0820× | 1.0624× |
| Complete request | t0_8 | t1_16 | 1.0993× | 6/8 | 1.0881× | 1.0993× | 1.0428× |
| Time to first token | plain | unroll | 1.0392× | 6/8 | 1.0699× | 1.0194× | 1.0460× |
| Time to first token | plain | t0_8 | 1.0495× | 6/8 | 1.0835× | 1.0373× | 1.0603× |
| Time to first token | plain | t1_16 | 1.0655× | 6/8 | 1.1508× | 1.0616× | 1.0962× |
| Time to first token | unroll | t0_8 | 1.0219× | 6/8 | 1.0263× | 1.0125× | 1.0137× |
| Time to first token | unroll | t1_16 | 1.0465× | 5/8 | 1.0511× | 0.9999× | 1.0480× |
| Time to first token | t0_8 | t1_16 | 1.0410× | 4/8 | 0.9532× | 1.1542× | 1.0339× |
| Server prompt | plain | unroll | 1.0428× | 7/8 | 1.0710× | 1.0230× | 1.0469× |
| Server prompt | plain | t0_8 | 1.0547× | 7/8 | 1.0889× | 1.0408× | 1.0626× |
| Server prompt | plain | t1_16 | 1.0665× | 6/8 | 1.1478× | 1.0621× | 1.0957× |
| Server prompt | unroll | t0_8 | 1.0212× | 6/8 | 1.0250× | 1.0148× | 1.0150× |
| Server prompt | unroll | t1_16 | 1.0424× | 5/8 | 1.0502× | 0.9956× | 1.0467× |
| Server prompt | t0_8 | t1_16 | 1.0408× | 5/8 | 0.9545× | 1.1520× | 1.0312× |
| Server decode | plain | unroll | 1.0220× | 4/8 | 1.0220× | 1.0133× | 1.0212× |
| Server decode | plain | t0_8 | 1.0501× | 7/8 | 1.0309× | 1.0631× | 1.0415× |
| Server decode | plain | t1_16 | 1.1119× | 7/8 | 1.1044× | 1.2207× | 1.0911× |
| Server decode | unroll | t0_8 | 1.0267× | 6/8 | 1.0267× | 1.0303× | 1.0198× |
| Server decode | unroll | t1_16 | 1.0814× | 6/8 | 1.0814× | 1.0864× | 1.0685× |
| Server decode | t0_8 | t1_16 | 1.1035× | 6/8 | 1.1437× | 1.0578× | 1.0477× |

<details>
<summary>CPU cache question comparisons</summary>

| Interval | Left | Right | Paired | Right wins | Left first | Right first | Overall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| First to last token | plain | unroll | 1.0471× | 5/8 | 0.9836× | 1.0534× | 1.0645× |
| First to last token | plain | t0_8 | 1.0717× | 5/8 | 0.9937× | 1.0717× | 1.0309× |
| First to last token | plain | t1_16 | 1.0712× | 5/8 | 1.0000× | 1.2666× | 1.0560× |
| First to last token | unroll | t0_8 | 0.9689× | 2/8 | 0.9823× | 0.9589× | 0.9684× |
| First to last token | unroll | t1_16 | 1.0027× | 4/8 | 0.9900× | 1.0266× | 0.9920× |
| First to last token | t0_8 | t1_16 | 1.0488× | 5/8 | 1.0388× | 1.0748× | 1.0244× |
| Complete request | plain | unroll | 1.0491× | 6/8 | 1.0029× | 1.0558× | 1.0716× |
| Complete request | plain | t0_8 | 1.0793× | 5/8 | 1.0045× | 1.0793× | 1.0406× |
| Complete request | plain | t1_16 | 1.0853× | 5/8 | 1.0143× | 1.2747× | 1.0656× |
| Complete request | unroll | t0_8 | 0.9611× | 2/8 | 0.9727× | 0.9603× | 0.9710× |
| Complete request | unroll | t1_16 | 1.0159× | 4/8 | 0.9997× | 1.0287× | 0.9944× |
| Complete request | t0_8 | t1_16 | 1.0493× | 5/8 | 1.0319× | 1.0721× | 1.0240× |
| Time to first token | plain | unroll | 1.0404× | 5/8 | 1.1923× | 1.0404× | 1.1324× |
| Time to first token | plain | t0_8 | 1.0616× | 7/8 | 1.0616× | 1.0532× | 1.1250× |
| Time to first token | plain | t1_16 | 1.0927× | 7/8 | 1.1121× | 1.0874× | 1.1487× |
| Time to first token | unroll | t0_8 | 1.0264× | 6/8 | 1.0264× | 1.0339× | 0.9935× |
| Time to first token | unroll | t1_16 | 1.0478× | 5/8 | 1.0051× | 1.0478× | 1.0143× |
| Time to first token | t0_8 | t1_16 | 1.0266× | 6/8 | 1.0266× | 1.0489× | 1.0210× |
| Server prompt | plain | unroll | 1.0581× | 5/8 | 1.1617× | 1.0581× | 1.1376× |
| Server prompt | plain | t0_8 | 1.0486× | 6/8 | 1.0335× | 1.0617× | 1.1251× |
| Server prompt | plain | t1_16 | 1.0927× | 7/8 | 1.1056× | 1.0880× | 1.1443× |
| Server prompt | unroll | t0_8 | 1.0183× | 4/8 | 1.0243× | 1.0183× | 0.9890× |
| Server prompt | unroll | t1_16 | 1.0466× | 5/8 | 0.9934× | 1.0500× | 1.0059× |
| Server prompt | t0_8 | t1_16 | 1.0217× | 6/8 | 1.0191× | 1.0563× | 1.0171× |
| Server decode | plain | unroll | 1.0444× | 5/8 | 0.9860× | 1.0507× | 1.0645× |
| Server decode | plain | t0_8 | 1.0706× | 5/8 | 0.9961× | 1.0706× | 1.0308× |
| Server decode | plain | t1_16 | 1.0741× | 5/8 | 1.0029× | 1.2666× | 1.0567× |
| Server decode | unroll | t0_8 | 0.9688× | 2/8 | 0.9813× | 0.9570× | 0.9684× |
| Server decode | unroll | t1_16 | 1.0029× | 4/8 | 0.9900× | 1.0267× | 0.9926× |
| Server decode | t0_8 | t1_16 | 1.0487× | 5/8 | 1.0388× | 1.0747× | 1.0251× |

</details>

<details>
<summary>Library newsletter comparisons</summary>

| Interval | Left | Right | Paired | Right wins | Left first | Right first | Overall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| First to last token | plain | unroll | 1.0279× | 5/8 | 1.0279× | 0.9916× | 0.9959× |
| First to last token | plain | t0_8 | 1.0545× | 5/8 | 1.0812× | 1.0132× | 1.0499× |
| First to last token | plain | t1_16 | 1.1304× | 7/8 | 1.1231× | 1.1633× | 1.1144× |
| First to last token | unroll | t0_8 | 1.0590× | 6/8 | 1.0590× | 1.0468× | 1.0542× |
| First to last token | unroll | t1_16 | 1.0751× | 7/8 | 1.0742× | 1.1257× | 1.1191× |
| First to last token | t0_8 | t1_16 | 1.0891× | 6/8 | 1.1624× | 1.0383× | 1.0615× |
| Complete request | plain | unroll | 1.0138× | 4/8 | 1.0152× | 0.9987× | 1.0091× |
| Complete request | plain | t0_8 | 1.0224× | 7/8 | 1.0734× | 1.0223× | 1.0505× |
| Complete request | plain | t1_16 | 1.1726× | 7/8 | 1.1727× | 1.1208× | 1.1049× |
| Complete request | unroll | t0_8 | 1.0478× | 6/8 | 1.0498× | 1.0188× | 1.0410× |
| Complete request | unroll | t1_16 | 1.1374× | 5/8 | 1.1374× | 1.1077× | 1.0949× |
| Complete request | t0_8 | t1_16 | 1.1026× | 6/8 | 1.0967× | 1.1026× | 1.0518× |
| Time to first token | plain | unroll | 1.0226× | 6/8 | 1.0416× | 1.0116× | 1.0345× |
| Time to first token | plain | t0_8 | 1.0565× | 6/8 | 1.0605× | 1.0357× | 1.0515× |
| Time to first token | plain | t1_16 | 1.0349× | 6/8 | 1.1536× | 1.0289× | 1.0889× |
| Time to first token | unroll | t0_8 | 1.0253× | 6/8 | 1.0309× | 1.0119× | 1.0164× |
| Time to first token | unroll | t1_16 | 1.0317× | 5/8 | 1.0706× | 0.9792× | 1.0526× |
| Time to first token | t0_8 | t1_16 | 1.0384× | 5/8 | 0.9515× | 1.1634× | 1.0356× |
| Server prompt | plain | unroll | 1.0250× | 6/8 | 1.0426× | 1.0128× | 1.0350× |
| Server prompt | plain | t0_8 | 1.0612× | 6/8 | 1.0643× | 1.0383× | 1.0541× |
| Server prompt | plain | t1_16 | 1.0360× | 6/8 | 1.1536× | 1.0293× | 1.0891× |
| Server prompt | unroll | t0_8 | 1.0246× | 7/8 | 1.0318× | 1.0133× | 1.0185× |
| Server prompt | unroll | t1_16 | 1.0316× | 5/8 | 1.0714× | 0.9770× | 1.0523× |
| Server prompt | t0_8 | t1_16 | 1.0382× | 5/8 | 0.9530× | 1.1596× | 1.0331× |
| Server decode | plain | unroll | 1.0274× | 5/8 | 1.0274× | 0.9909× | 0.9955× |
| Server decode | plain | t0_8 | 1.0520× | 5/8 | 1.0811× | 1.0109× | 1.0483× |
| Server decode | plain | t1_16 | 1.1309× | 7/8 | 1.1239× | 1.1624× | 1.1142× |
| Server decode | unroll | t0_8 | 1.0586× | 6/8 | 1.0586× | 1.0438× | 1.0530× |
| Server decode | unroll | t1_16 | 1.0752× | 7/8 | 1.0744× | 1.1255× | 1.1192× |
| Server decode | t0_8 | t1_16 | 1.0895× | 6/8 | 1.1648× | 1.0390× | 1.0628× |

</details>
