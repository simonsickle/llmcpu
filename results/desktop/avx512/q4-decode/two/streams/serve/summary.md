# Two simultaneous Qwen2.5 1.5B requests on three CPU workers

[Method](README.md) · [All comparisons](captures.json) · [Native checks](native.log) · [Build](build.json) · [Single-worker screen](../summary.md)

For each recorded CPU path, all three two-slot settings matched the serial reference on prompt and output IDs, text and every delivered token’s FP32 vocabulary score digest. Each setting processes 223 input tokens and returns 128 tokens across the two answers.

A two-input call computes one new token for each slot. Up to 63 such calls are possible after the first tokens. The marker confirms the first use of the selected loop. It does not count how many matrix products used it.

| CPU path | Log | Setting | Target calls | Two-input calls | FP32 scores checked | Variant marker |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [AVX-512 VNNI](raw/dual213-check.json.gz) | [Log](raw/dual213-check.log.gz) | solo | 128 | 0 | 19,447,808 | 0 |
| [AVX-512 VNNI](raw/dual213-check.json.gz) | [Log](raw/dual213-check.log.gz) | plain | 65 | 63 | 19,447,808 | 0 |
| [AVX-512 VNNI](raw/dual213-check.json.gz) | [Log](raw/dual213-check.log.gz) | split | 66 | 62 | 19,447,808 | 1 |
| [AVX-512 VNNI](raw/dual213-check.json.gz) | [Log](raw/dual213-check.log.gz) | t0_2 | 65 | 63 | 19,447,808 | 1 |
| [AVX2](raw/dual213-avx2.json.gz) | [Log](raw/dual213-avx2.log.gz) | solo | 128 | 0 | 19,447,808 | 0 |
| [AVX2](raw/dual213-avx2.json.gz) | [Log](raw/dual213-avx2.log.gz) | plain | 65 | 63 | 19,447,808 | 0 |
| [AVX2](raw/dual213-avx2.json.gz) | [Log](raw/dual213-avx2.log.gz) | split | 66 | 62 | 19,447,808 | 0 |
| [AVX2](raw/dual213-avx2.json.gz) | [Log](raw/dual213-avx2.log.gz) | t0_2 | 66 | 62 | 19,447,808 | 0 |

## Six matched rounds with AVX-512 VNNI

[Raw timings](raw/dual213-time.json.gz) · [Log](raw/dual213-time.log.gz)

Each timed pair reproduced the AVX-512 answers. Combined throughput divides 128 tokens by the median time from simultaneous release until both streams closed. This includes the two prompts and excludes startup and warm-up. Times are medians in milliseconds. The final column shows the number of two-input calls in each measured round.

| Setting | Combined tokens/s | Both complete | Both first tokens | Later first to later last | Two-input calls |
| --- | ---: | ---: | ---: | ---: | --- |
| plain | 29.45 | 4,347.01 | 1,204.24 | 3,133.22 | 63, 62, 63, 62, 62, 62 |
| split | 30.55 | 4,190.34 | 1,348.19 | 2,833.39 | 62, 63, 62, 63, 63, 62 |
| t0_2 | 31.25 | 4,095.65 | 1,236.31 | 2,829.82 | 63, 63, 63, 62, 63, 62 |

Each paired ratio is the median of six left/right duration ratios. Above one favors the right setting. Each order column covers three rounds. Overall divides the sums. Individual request times run from that request’s submission through stream closure.

| Interval | Left | Right | Left ms | Right ms | Paired | Right wins | Left first | Right first | Overall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both complete | plain | split | 4,347.01 | 4,190.34 | 1.0892× | 6/6 | 1.0190× | 1.2096× | 1.1196× |
| Both complete | plain | t0_2 | 4,347.01 | 4,095.65 | 1.1033× | 5/6 | 1.0551× | 1.2680× | 1.1078× |
| Both complete | split | t0_2 | 4,190.34 | 4,095.65 | 0.9813× | 2/6 | 0.9703× | 0.9923× | 0.9895× |
| Both first tokens | plain | split | 1,204.24 | 1,348.19 | 0.9160× | 2/6 | 0.8762× | 1.0122× | 0.9259× |
| Both first tokens | plain | t0_2 | 1,204.24 | 1,236.31 | 0.9818× | 2/6 | 0.9655× | 1.0523× | 0.9673× |
| Both first tokens | split | t0_2 | 1,348.19 | 1,236.31 | 1.0294× | 3/6 | 1.0727× | 0.9752× | 1.0448× |
| Later first to later last | plain | split | 3,133.22 | 2,833.39 | 1.1862× | 6/6 | 1.0916× | 1.3092× | 1.2121× |
| Later first to later last | plain | t0_2 | 3,133.22 | 2,829.82 | 1.1421× | 5/6 | 1.0944× | 1.3534× | 1.1696× |
| Later first to later last | split | t0_2 | 2,833.39 | 2,829.82 | 0.9676× | 3/6 | 0.9087× | 1.0532× | 0.9649× |
| Cache question | plain | split | 4,329.11 | 4,171.47 | 1.0891× | 6/6 | 1.0142× | 1.1996× | 1.1166× |
| Cache question | plain | t0_2 | 4,329.11 | 4,095.50 | 1.1041× | 5/6 | 1.0551× | 1.2678× | 1.1064× |
| Cache question | split | t0_2 | 4,171.47 | 4,095.50 | 0.9811× | 2/6 | 0.9703× | 0.9920× | 0.9909× |
| Newsletter | plain | split | 4,346.78 | 4,190.11 | 1.0920× | 6/6 | 1.0233× | 1.2096× | 1.1219× |
| Newsletter | plain | t0_2 | 4,346.78 | 4,095.28 | 1.1033× | 5/6 | 1.0552× | 1.2588× | 1.1063× |
| Newsletter | split | t0_2 | 4,190.11 | 4,095.28 | 0.9761× | 2/6 | 0.9599× | 0.9923× | 0.9861× |

### Duration ratios by round

Both complete uses stream closure. Later first to later last runs from the later first token to the later final token, which can come from a different stream.

| Interval | Left / right | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both complete | plain / split | 1.0142× | 1.0190× | 1.1106× | 1.2096× | 1.0677× | 1.3147× |
| Both complete | plain / t0_2 | 1.0551× | 0.8554× | 1.0776× | 1.1289× | 1.2680× | 1.3046× |
| Both complete | split / t0_2 | 1.0404× | 0.8394× | 0.9703× | 0.9332× | 1.1875× | 0.9923× |
| Later first to later last | plain / split | 1.0661× | 1.0916× | 1.2058× | 1.3092× | 1.1667× | 1.4516× |
| Later first to later last | plain / t0_2 | 1.0944× | 0.8558× | 1.0674× | 1.1897× | 1.3534× | 1.5288× |
| Later first to later last | split / t0_2 | 1.0266× | 0.7840× | 0.8852× | 0.9087× | 1.1600× | 1.0532× |
