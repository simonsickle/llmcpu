# Combining Q4_K and Q6_K singleton kernels

[Method](README.md) · [Build](build.json) · [All ratios](captures.json) · [Q4_K checks](q4.log) · [Q6_K checks](native.log)

The same binary runs four settings. A uses the original rows, B groups Q4_K rows, C groups Q6_K rows and D enables both. The score checks include the arithmetic warm-up. Counts describe one setting. All four must match the earlier single-row score trace on that CPU path.

| Model | CPU path | Console | Requests | Prompt IDs | Output IDs | EOS | FP32 per setting |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| qwen2.5-1.5b | [Automatic](raw/gemv134-q2-check.json.gz) | [Log](raw/gemv134-q2-check.log.gz) | 3 | 386 | 114 | 1 | 17,320,704 |
| qwen2.5-1.5b | [AVX2](raw/gemv134-q2-avx2.json.gz) | [Log](raw/gemv134-q2-avx2.log.gz) | 2 | 91 | 50 | 1 | 7,596,800 |
| qwen3-4b | [Automatic](raw/gemv134-q3-check.json.gz) | [Log](raw/gemv134-q3-check.log.gz) | 3 | 323 | 114 | 1 | 17,320,704 |
| qwen3-4b | [AVX2](raw/gemv134-q3-avx2.json.gz) | [Log](raw/gemv134-q3-avx2.log.gz) | 2 | 49 | 50 | 1 | 7,596,800 |

## qwen2.5-1.5b on three workers

[Original timings](raw/gemv134-q2-time.json.gz) · [Console](raw/gemv134-q2-time.log.gz)

These are median times in milliseconds. The combined rows sum times within each launch before taking medians. Tokens/s covers the intervals after each first token, using 47 tokens for the CPU cache question and 63 for the library newsletter.

| Request | Setting | First to last | Complete | First token | Server decode | Server prompt | Tokens/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both requests | A | 4,315.53 | 6,273.15 | 1,895.30 | 4,315.44 | 1,890.04 | 25.49 |
| Both requests | B | 3,762.42 | 5,632.84 | 1,920.51 | 3,761.82 | 1,916.17 | 29.24 |
| Both requests | C | 4,222.58 | 6,034.46 | 1,853.76 | 4,221.17 | 1,852.33 | 26.05 |
| Both requests | D | 4,074.69 | 5,842.52 | 1,766.99 | 4,077.94 | 1,764.88 | 27.00 |
| CPU cache question | A | 1,818.54 | 2,167.05 | 316.78 | 1,818.54 | 316.21 | 25.84 |
| CPU cache question | B | 1,606.62 | 1,949.26 | 356.81 | 1,606.62 | 356.08 | 29.25 |
| CPU cache question | C | 1,818.59 | 2,203.53 | 336.65 | 1,818.57 | 336.05 | 25.84 |
| CPU cache question | D | 1,592.84 | 1,931.64 | 331.38 | 1,593.95 | 329.61 | 29.51 |
| Library newsletter | A | 2,481.44 | 4,101.09 | 1,609.14 | 2,481.37 | 1,606.34 | 25.39 |
| Library newsletter | B | 2,137.99 | 3,678.76 | 1,568.41 | 2,138.65 | 1,566.73 | 29.47 |
| Library newsletter | C | 2,452.77 | 3,941.32 | 1,509.31 | 2,452.78 | 1,507.99 | 25.69 |
| Library newsletter | D | 2,370.85 | 3,912.79 | 1,456.23 | 2,370.86 | 1,454.81 | 26.57 |

### Both requests combined

Paired divides the left time by the right time in each round and takes the median. Above one favors the right setting. The order columns show the four-round medians for each relative order. Overall divides sums across all eight rounds. Ties count as zero wins.

| Interval, left / right | Paired | Right wins | Left first | Right first | Overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| First to last token, A / B | 1.1543× | 8/8 | 1.1569× | 1.1084× | 1.1356× |
| Complete request, A / B | 1.1008× | 7/8 | 1.1008× | 1.0910× | 1.0877× |
| Time to first token, A / B | 0.9979× | 4/8 | 1.0031× | 0.9633× | 0.9928× |
| Server decode, A / B | 1.1542× | 8/8 | 1.1569× | 1.1086× | 1.1358× |
| Server prompt, A / B | 0.9986× | 4/8 | 1.0046× | 0.9629× | 0.9926× |
| First to last token, A / C | 1.0351× | 5/8 | 1.0180× | 1.0351× | 1.0264× |
| Complete request, A / C | 1.0446× | 5/8 | 1.0098× | 1.0483× | 1.0278× |
| Time to first token, A / C | 1.0367× | 6/8 | 1.0177× | 1.0703× | 1.0311× |
| Server decode, A / C | 1.0355× | 5/8 | 1.0182× | 1.0355× | 1.0266× |
| Server prompt, A / C | 1.0363× | 6/8 | 1.0180× | 1.0700× | 1.0306× |
| First to last token, A / D | 1.0453× | 6/8 | 1.1059× | 1.0394× | 1.0727× |
| Complete request, A / D | 1.0392× | 6/8 | 1.0994× | 1.0392× | 1.0587× |
| Time to first token, A / D | 1.0185× | 5/8 | 1.0458× | 1.0135× | 1.0289× |
| Server decode, A / D | 1.0448× | 6/8 | 1.1059× | 1.0387× | 1.0729× |
| Server prompt, A / D | 1.0189× | 5/8 | 1.0449× | 1.0139× | 1.0284× |
| First to last token, B / C | 0.9094× | 0/8 | 0.8912× | 0.9178× | 0.9038× |
| Complete request, B / C | 0.9454× | 2/8 | 0.9464× | 0.9388× | 0.9450× |
| Time to first token, B / C | 1.0302× | 6/8 | 1.0660× | 0.9879× | 1.0385× |
| Server decode, B / C | 0.9094× | 0/8 | 0.8904× | 0.9178× | 0.9039× |
| Server prompt, B / C | 1.0291× | 5/8 | 1.0668× | 0.9867× | 1.0383× |
| First to last token, B / D | 0.9217× | 3/8 | 0.9563× | 0.9133× | 0.9446× |
| Complete request, B / D | 0.9818× | 4/8 | 1.0098× | 0.9316× | 0.9733× |
| Time to first token, B / D | 1.0068× | 5/8 | 1.1171× | 0.9978× | 1.0363× |
| Server decode, B / D | 0.9216× | 3/8 | 0.9560× | 0.9129× | 0.9446× |
| Server prompt, B / D | 1.0068× | 5/8 | 1.1163× | 0.9967× | 1.0361× |
| First to last token, C / D | 1.0347× | 5/8 | 1.0133× | 1.0912× | 1.0452× |
| Complete request, C / D | 1.0437× | 5/8 | 1.0293× | 1.0667× | 1.0300× |
| Time to first token, C / D | 1.0044× | 5/8 | 0.9971× | 1.0212× | 0.9978× |
| Server decode, C / D | 1.0356× | 5/8 | 1.0132× | 1.0912× | 1.0450× |
| Server prompt, C / D | 1.0056× | 5/8 | 0.9982× | 1.0209× | 0.9979× |

<details>
<summary>CPU cache question comparisons</summary>

| Interval, left / right | Paired | Right wins | Left first | Right first | Overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| First to last token, A / B | 1.1053× | 6/8 | 1.1053× | 1.0859× | 1.0671× |
| Complete request, A / B | 1.0572× | 5/8 | 1.0497× | 1.0683× | 1.0402× |
| Time to first token, A / B | 0.9446× | 4/8 | 0.9240× | 0.9934× | 0.9176× |
| Server decode, A / B | 1.1056× | 6/8 | 1.1056× | 1.0859× | 1.0673× |
| Server prompt, A / B | 0.9456× | 4/8 | 0.9242× | 0.9934× | 0.9158× |
| First to last token, A / C | 0.9732× | 2/8 | 1.0696× | 0.9732× | 0.9882× |
| Complete request, A / C | 0.9725× | 2/8 | 1.0416× | 0.9725× | 0.9865× |
| Time to first token, A / C | 0.9519× | 3/8 | 0.9519× | 0.9466× | 0.9774× |
| Server decode, A / C | 0.9732× | 2/8 | 1.0708× | 0.9732× | 0.9885× |
| Server prompt, A / C | 0.9509× | 3/8 | 0.9509× | 0.9448× | 0.9745× |
| First to last token, A / D | 1.0435× | 6/8 | 1.0784× | 1.0283× | 1.0574× |
| Complete request, A / D | 1.0336× | 5/8 | 1.0770× | 1.0235× | 1.0438× |
| Time to first token, A / D | 0.9574× | 3/8 | 0.9542× | 0.9574× | 0.9795× |
| Server decode, A / D | 1.0422× | 6/8 | 1.0785× | 1.0271× | 1.0576× |
| Server prompt, A / D | 0.9611× | 3/8 | 0.9544× | 0.9611× | 0.9792× |
| First to last token, B / C | 0.9582× | 3/8 | 0.9691× | 0.9582× | 0.9261× |
| Complete request, B / C | 0.9820× | 3/8 | 0.9946× | 0.9820× | 0.9484× |
| Time to first token, B / C | 1.0604× | 6/8 | 1.0441× | 1.1047× | 1.0651× |
| Server decode, B / C | 0.9583× | 3/8 | 0.9696× | 0.9583× | 0.9262× |
| Server prompt, B / C | 1.0602× | 6/8 | 1.0439× | 1.1045× | 1.0641× |
| First to last token, B / D | 0.9745× | 3/8 | 1.0458× | 0.9552× | 0.9909× |
| Complete request, B / D | 0.9932× | 4/8 | 1.0835× | 0.9656× | 1.0035× |
| Time to first token, B / D | 1.0260× | 5/8 | 1.0975× | 1.0153× | 1.0675× |
| Server decode, B / D | 0.9738× | 3/8 | 1.0463× | 0.9550× | 0.9909× |
| Server prompt, B / D | 1.0259× | 5/8 | 1.0975× | 1.0181× | 1.0692× |
| First to last token, C / D | 1.0609× | 7/8 | 1.0609× | 1.0507× | 1.0699× |
| Complete request, C / D | 1.0510× | 5/8 | 1.0690× | 1.0278× | 1.0580× |
| Time to first token, C / D | 0.9695× | 3/8 | 1.0513× | 0.9229× | 1.0022× |
| Server decode, C / D | 1.0596× | 7/8 | 1.0596× | 1.0507× | 1.0699× |
| Server prompt, C / D | 0.9696× | 3/8 | 1.0514× | 0.9230× | 1.0048× |

</details>

<details>
<summary>Library newsletter comparisons</summary>

| Interval, left / right | Paired | Right wins | Left first | Right first | Overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| First to last token, A / B | 1.1661× | 8/8 | 1.1651× | 1.1703× | 1.1872× |
| Complete request, A / B | 1.0993× | 8/8 | 1.0969× | 1.1335× | 1.1131× |
| Time to first token, A / B | 0.9840× | 3/8 | 1.0035× | 0.9573× | 1.0101× |
| Server decode, A / B | 1.1665× | 8/8 | 1.1652× | 1.1702× | 1.1874× |
| Server prompt, A / B | 0.9846× | 3/8 | 1.0036× | 0.9569× | 1.0102× |
| First to last token, A / C | 1.0327× | 5/8 | 0.9912× | 1.0834× | 1.0539× |
| Complete request, A / C | 1.0479× | 5/8 | 1.0040× | 1.0949× | 1.0498× |
| Time to first token, A / C | 1.0672× | 6/8 | 1.0327× | 1.0862× | 1.0431× |
| Server decode, A / C | 1.0334× | 5/8 | 0.9915× | 1.0841× | 1.0542× |
| Server prompt, A / C | 1.0682× | 6/8 | 1.0334× | 1.0869× | 1.0430× |
| First to last token, A / D | 1.0465× | 5/8 | 1.1244× | 1.0145× | 1.0834× |
| Complete request, A / D | 1.0271× | 5/8 | 1.1100× | 1.0145× | 1.0664× |
| Time to first token, A / D | 1.0307× | 6/8 | 1.0808× | 1.0307× | 1.0398× |
| Server decode, A / D | 1.0464× | 5/8 | 1.1244× | 1.0144× | 1.0835× |
| Server prompt, A / D | 1.0307× | 6/8 | 1.0809× | 1.0307× | 1.0393× |
| First to last token, B / C | 0.8958× | 1/8 | 0.8958× | 0.9298× | 0.8877× |
| Complete request, B / C | 0.9401× | 1/8 | 0.9565× | 0.9312× | 0.9431× |
| Time to first token, B / C | 1.0260× | 6/8 | 1.0615× | 0.9650× | 1.0326× |
| Server decode, B / C | 0.8965× | 1/8 | 0.8965× | 0.9299× | 0.8878× |
| Server prompt, B / C | 1.0255× | 6/8 | 1.0614× | 0.9637× | 1.0325× |
| First to last token, B / D | 0.8953× | 2/8 | 0.8633× | 0.9291× | 0.9126× |
| Complete request, B / D | 0.9416× | 3/8 | 0.9699× | 0.9189× | 0.9580× |
| Time to first token, B / D | 1.0150× | 5/8 | 1.1027× | 0.9866× | 1.0294× |
| Server decode, B / D | 0.8950× | 2/8 | 0.8627× | 0.9291× | 0.9125× |
| Server prompt, B / D | 1.0144× | 5/8 | 1.1023× | 0.9853× | 1.0288× |
| First to last token, C / D | 0.9667× | 3/8 | 0.9461× | 1.1104× | 1.0280× |
| Complete request, C / D | 1.0232× | 5/8 | 0.9805× | 1.0815× | 1.0158× |
| Time to first token, C / D | 0.9946× | 3/8 | 0.9732× | 1.0360× | 0.9969× |
| Server decode, C / D | 0.9675× | 3/8 | 0.9469× | 1.1098× | 1.0278× |
| Server prompt, C / D | 0.9946× | 3/8 | 0.9733× | 1.0356× | 0.9964× |

</details>

## qwen3-4b on three workers

[Original timings](raw/gemv134-q3-time.json.gz) · [Console](raw/gemv134-q3-time.log.gz)

These are median times in milliseconds. The combined rows sum times within each launch before taking medians. Tokens/s covers the intervals after each first token, using 47 tokens for the CPU cache question and 63 for the library newsletter.

| Request | Setting | First to last | Complete | First token | Server decode | Server prompt | Tokens/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both requests | A | 11,506.97 | 16,008.97 | 4,482.78 | 11,507.83 | 4,478.43 | 9.56 |
| Both requests | B | 10,320.82 | 14,652.58 | 4,669.92 | 10,322.34 | 4,666.75 | 10.66 |
| Both requests | C | 11,755.87 | 16,496.78 | 4,949.42 | 11,758.30 | 4,945.05 | 9.36 |
| Both requests | D | 10,132.14 | 14,798.23 | 4,541.85 | 10,133.24 | 4,538.90 | 10.86 |
| CPU cache question | A | 4,899.51 | 5,521.97 | 564.69 | 4,898.34 | 561.84 | 9.59 |
| CPU cache question | B | 4,239.22 | 4,855.87 | 626.64 | 4,239.27 | 625.81 | 11.09 |
| CPU cache question | C | 4,762.66 | 5,389.68 | 649.85 | 4,764.09 | 647.43 | 9.87 |
| CPU cache question | D | 4,129.61 | 4,707.15 | 621.28 | 4,130.71 | 620.52 | 11.38 |
| Library newsletter | A | 6,470.50 | 10,510.08 | 3,925.44 | 6,472.12 | 3,922.97 | 9.74 |
| Library newsletter | B | 6,055.82 | 9,946.28 | 4,072.69 | 6,055.74 | 4,069.19 | 10.40 |
| Library newsletter | C | 6,901.38 | 11,131.90 | 4,344.55 | 6,901.59 | 4,340.82 | 9.13 |
| Library newsletter | D | 6,126.90 | 10,104.97 | 3,956.72 | 6,127.92 | 3,953.49 | 10.28 |

### Both requests combined

Paired divides the left time by the right time in each round and takes the median. Above one favors the right setting. The order columns show the four-round medians for each relative order. Overall divides sums across all eight rounds. Ties count as zero wins.

| Interval, left / right | Paired | Right wins | Left first | Right first | Overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| First to last token, A / B | 1.1203× | 7/8 | 1.1688× | 1.0613× | 1.1151× |
| Complete request, A / B | 1.0947× | 5/8 | 1.1192× | 1.0259× | 1.0730× |
| Time to first token, A / B | 0.9919× | 3/8 | 1.0069× | 0.9540× | 0.9804× |
| Server decode, A / B | 1.1201× | 7/8 | 1.1688× | 1.0613× | 1.1151× |
| Server prompt, A / B | 0.9921× | 3/8 | 1.0068× | 0.9539× | 0.9801× |
| First to last token, A / C | 0.9912× | 3/8 | 1.0633× | 0.9406× | 0.9622× |
| Complete request, A / C | 0.9887× | 3/8 | 1.0104× | 0.9421× | 0.9514× |
| Time to first token, A / C | 0.9395× | 2/8 | 0.8930× | 0.9474× | 0.9252× |
| Server decode, A / C | 0.9912× | 3/8 | 1.0631× | 0.9406× | 0.9623× |
| Server prompt, A / C | 0.9394× | 2/8 | 0.8933× | 0.9475× | 0.9251× |
| First to last token, A / D | 1.1413× | 7/8 | 1.1413× | 1.1820× | 1.1311× |
| Complete request, A / D | 1.0803× | 7/8 | 1.0803× | 1.1070× | 1.0817× |
| Time to first token, A / D | 0.9957× | 4/8 | 0.9957× | 0.9554× | 0.9752× |
| Server decode, A / D | 1.1411× | 7/8 | 1.1411× | 1.1817× | 1.1310× |
| Server prompt, A / D | 0.9959× | 4/8 | 0.9959× | 0.9558× | 0.9751× |
| First to last token, B / C | 0.8848× | 0/8 | 0.8898× | 0.8436× | 0.8629× |
| Complete request, B / C | 0.8913× | 1/8 | 0.9216× | 0.8307× | 0.8867× |
| Time to first token, B / C | 0.9507× | 2/8 | 1.0427× | 0.8816× | 0.9438× |
| Server decode, B / C | 0.8850× | 0/8 | 0.8901× | 0.8435× | 0.8630× |
| Server prompt, B / C | 0.9505× | 2/8 | 1.0421× | 0.8815× | 0.9439× |
| First to last token, B / D | 1.0019× | 5/8 | 1.0359× | 0.9859× | 1.0143× |
| Complete request, B / D | 1.0156× | 5/8 | 1.0429× | 0.9456× | 1.0081× |
| Time to first token, B / D | 1.0131× | 5/8 | 1.0601× | 0.9388× | 0.9948× |
| Server decode, B / D | 1.0017× | 5/8 | 1.0362× | 0.9860× | 1.0143× |
| Server prompt, B / D | 1.0137× | 5/8 | 1.0595× | 0.9388× | 0.9948× |
| First to last token, C / D | 1.1675× | 8/8 | 1.1876× | 1.1647× | 1.1755× |
| Complete request, C / D | 1.1340× | 8/8 | 1.1267× | 1.1394× | 1.1370× |
| Time to first token, C / D | 1.0463× | 6/8 | 0.9707× | 1.1338× | 1.0540× |
| Server decode, C / D | 1.1673× | 8/8 | 1.1876× | 1.1641× | 1.1754× |
| Server prompt, C / D | 1.0472× | 6/8 | 0.9704× | 1.1337× | 1.0540× |

<details>
<summary>CPU cache question comparisons</summary>

| Interval, left / right | Paired | Right wins | Left first | Right first | Overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| First to last token, A / B | 1.1694× | 7/8 | 1.2291× | 1.0550× | 1.1481× |
| Complete request, A / B | 1.1374× | 7/8 | 1.1920× | 1.0259× | 1.1210× |
| Time to first token, A / B | 0.8840× | 3/8 | 0.9531× | 0.8756× | 0.9404× |
| Server decode, A / B | 1.1692× | 7/8 | 1.2291× | 1.0553× | 1.1481× |
| Server prompt, A / B | 0.8839× | 3/8 | 0.9527× | 0.8765× | 0.9390× |
| First to last token, A / C | 0.9686× | 3/8 | 1.0813× | 0.9499× | 0.9928× |
| Complete request, A / C | 0.9569× | 3/8 | 1.0540× | 0.9489× | 0.9822× |
| Time to first token, A / C | 0.8665× | 2/8 | 0.8665× | 0.9429× | 0.9032× |
| Server decode, A / C | 0.9686× | 3/8 | 1.0811× | 0.9501× | 0.9929× |
| Server prompt, A / C | 0.8675× | 2/8 | 0.8675× | 0.9405× | 0.9025× |
| First to last token, A / D | 1.2028× | 7/8 | 1.2028× | 1.2524× | 1.1747× |
| Complete request, A / D | 1.1684× | 7/8 | 1.1684× | 1.2238× | 1.1496× |
| Time to first token, A / D | 1.0302× | 4/8 | 1.1292× | 0.9055× | 0.9791× |
| Server decode, A / D | 1.2022× | 7/8 | 1.2022× | 1.2524× | 1.1748× |
| Server prompt, A / D | 1.0313× | 4/8 | 1.1305× | 0.9047× | 0.9774× |
| First to last token, B / C | 0.8766× | 1/8 | 0.8952× | 0.8420× | 0.8648× |
| Complete request, B / C | 0.9170× | 1/8 | 0.9209× | 0.8566× | 0.8761× |
| Time to first token, B / C | 0.9451× | 3/8 | 0.9451× | 0.9431× | 0.9604× |
| Server decode, B / C | 0.8767× | 1/8 | 0.8953× | 0.8421× | 0.8648× |
| Server prompt, B / C | 0.9500× | 3/8 | 0.9500× | 0.9390× | 0.9611× |
| First to last token, B / D | 1.0314× | 5/8 | 1.0464× | 1.0012× | 1.0232× |
| Complete request, B / D | 1.0319× | 5/8 | 1.0644× | 1.0034× | 1.0255× |
| Time to first token, B / D | 1.0460× | 5/8 | 1.2061× | 1.0160× | 1.0411× |
| Server decode, B / D | 1.0311× | 5/8 | 1.0461× | 1.0012× | 1.0233× |
| Server prompt, B / D | 1.0470× | 5/8 | 1.2064× | 1.0171× | 1.0409× |
| First to last token, C / D | 1.1595× | 7/8 | 1.1113× | 1.2258× | 1.1832× |
| Complete request, C / D | 1.1583× | 7/8 | 1.1129× | 1.2079× | 1.1705× |
| Time to first token, C / D | 0.9966× | 4/8 | 0.9966× | 1.0882× | 1.0841× |
| Server decode, C / D | 1.1591× | 7/8 | 1.1116× | 1.2248× | 1.1833× |
| Server prompt, C / D | 0.9946× | 4/8 | 0.9946× | 1.0948× | 1.0830× |

</details>

<details>
<summary>Library newsletter comparisons</summary>

| Interval, left / right | Paired | Right wins | Left first | Right first | Overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| First to last token, A / B | 1.1012× | 7/8 | 1.1277× | 1.0625× | 1.0924× |
| Complete request, A / B | 1.0890× | 5/8 | 1.0890× | 1.0381× | 1.0501× |
| Time to first token, A / B | 1.0144× | 5/8 | 1.0293× | 0.9587× | 0.9866× |
| Server decode, A / B | 1.1011× | 7/8 | 1.1277× | 1.0624× | 1.0923× |
| Server prompt, A / B | 1.0144× | 5/8 | 1.0293× | 0.9586× | 0.9865× |
| First to last token, A / C | 0.9689× | 3/8 | 1.0082× | 0.8958× | 0.9412× |
| Complete request, A / C | 0.9395× | 3/8 | 0.9816× | 0.9153× | 0.9364× |
| Time to first token, A / C | 0.9453× | 2/8 | 0.9045× | 0.9524× | 0.9286× |
| Server decode, A / C | 0.9688× | 3/8 | 1.0082× | 0.8956× | 0.9412× |
| Server prompt, A / C | 0.9450× | 2/8 | 0.9040× | 0.9527× | 0.9285× |
| First to last token, A / D | 1.0995× | 7/8 | 1.0849× | 1.1071× | 1.1014× |
| Complete request, A / D | 1.0492× | 5/8 | 1.0492× | 1.0458× | 1.0502× |
| Time to first token, A / D | 0.9975× | 4/8 | 0.9975× | 0.9627× | 0.9747× |
| Server decode, A / D | 1.1000× | 7/8 | 1.0850× | 1.1067× | 1.1013× |
| Server prompt, A / D | 0.9975× | 4/8 | 0.9975× | 0.9632× | 0.9747× |
| First to last token, B / C | 0.8806× | 0/8 | 0.8925× | 0.8774× | 0.8616× |
| Complete request, B / C | 0.8977× | 1/8 | 0.9466× | 0.8393× | 0.8918× |
| Time to first token, B / C | 0.9536× | 3/8 | 1.0357× | 0.8700× | 0.9413× |
| Server decode, B / C | 0.8806× | 0/8 | 0.8927× | 0.8774× | 0.8617× |
| Server prompt, B / C | 0.9540× | 3/8 | 1.0354× | 0.8699× | 0.9412× |
| First to last token, B / D | 0.9978× | 4/8 | 1.0317× | 0.9756× | 1.0083× |
| Complete request, B / D | 1.0112× | 4/8 | 1.0338× | 0.9456× | 1.0001× |
| Time to first token, B / D | 1.0013× | 4/8 | 1.0606× | 0.9494× | 0.9880× |
| Server decode, B / D | 0.9982× | 4/8 | 1.0322× | 0.9757× | 1.0082× |
| Server prompt, B / D | 1.0013× | 4/8 | 1.0605× | 0.9497× | 0.9881× |
| First to last token, C / D | 1.1340× | 8/8 | 1.1596× | 1.1340× | 1.1702× |
| Complete request, C / D | 1.1157× | 8/8 | 1.0834× | 1.1403× | 1.1214× |
| Time to first token, C / D | 1.0302× | 6/8 | 0.9670× | 1.1463× | 1.0496× |
| Server decode, C / D | 1.1334× | 8/8 | 1.1593× | 1.1334× | 1.1700× |
| Server prompt, C / D | 1.0309× | 6/8 | 0.9669× | 1.1463× | 1.0497× |

</details>
