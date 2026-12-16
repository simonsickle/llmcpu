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
