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
