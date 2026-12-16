# One-shot CPU chat with mapped Qwen models

[Method](README.md) · [Commands and intervals](captures.json) · [Launcher patch](release.patch.gz) · [Launch manifest](launch.sha256)

A uses mapped weights. B uses the same file and adds `--tuned-ops`. On Qwen3 4B the preset also requests tuned attention. Each pair of settings must match within its CPU path. The table counts one setting. A length stop means the response reached the 192-token limit.

| Model | CPU path | Log | Prompt | Input IDs | Output IDs | Stop | FP32 scores |
| --- | --- | --- | --- | ---: | ---: | --- | ---: |
| qwen2.5-1.5b | [AVX-512](raw/apply153-q2-check.json.gz) | [Log](raw/apply153-q2-check.log.gz) | CPU cache | 54 | 49 | stop | 7,444,864 |
| qwen2.5-1.5b | [AVX-512](raw/apply153-q2-check.json.gz) | [Log](raw/apply153-q2-check.log.gz) | Library news | 303 | 192 | length | 29,171,712 |
| qwen2.5-1.5b | [AVX2](raw/apply153-q2-avx2.json.gz) | [Log](raw/apply153-q2-avx2.log.gz) | CPU cache | 54 | 49 | stop | 7,444,864 |
| qwen2.5-1.5b | [AVX2](raw/apply153-q2-avx2.json.gz) | [Log](raw/apply153-q2-avx2.log.gz) | Library news | 303 | 192 | length | 29,171,712 |
| qwen3-4b | [AVX-512](raw/apply153-q3-check.json.gz) | [Log](raw/apply153-q3-check.log.gz) | CPU cache | 33 | 77 | stop | 11,699,072 |
| qwen3-4b | [AVX-512](raw/apply153-q3-check.json.gz) | [Log](raw/apply153-q3-check.log.gz) | Library news | 282 | 95 | stop | 14,433,920 |
| qwen3-4b | [AVX2](raw/apply153-q3-avx2.json.gz) | [Log](raw/apply153-q3-avx2.log.gz) | CPU cache | 33 | 77 | stop | 11,699,072 |
| qwen3-4b | [AVX2](raw/apply153-q3-avx2.json.gz) | [Log](raw/apply153-q3-avx2.log.gz) | Library news | 282 | 95 | stop | 14,433,920 |

## AVX-512 replies

These are the model outputs, including any truncated text. Their accuracy was not graded.

### qwen2.5-1.5b · CPU cache

<pre>A CPU cache is like a temporary storage area for frequently used data in a computer&#x27;s CPU. This allows programs to access data faster, similar to how a smartphone&#x27;s RAM can speed up app performance by providing quick access to frequently used data.</pre>

### qwen2.5-1.5b · Library news

<pre>**Library Newsletter Update:**

**Monday:**
- The east entrance will be closed from 8 am to 10 am for repairs. Visitors can enter through the west door next to the bus shelter, which has a ramp.
- The branch will open at 10 am as usual.

**Tuesday:**
- The work will move to the ground floor, making computers and printers unavailable.
- The children&#x27;s room and upstairs reading desks will remain open.
- Staff can help visitors reserve a computer at the central branch.
- Printed reservation slips will be available at the help desk.

**Wednesday:**
- The whole building will be closed for renovations. A mobile library will be parked across the street in front of the community garden from 11 am to 4 pm. It will carry reserved titles and a small collection of new books.
- Visitors should bring their library cards to access the mobile library.

**Thursday:**
- Both doors, all</pre>

### qwen3-4b · CPU cache

<pre>A CPU cache is a small, fast memory located inside the processor that stores frequently used data to reduce the time needed to access it. Think of it like keeping a copy of your favorite book in your pocket instead of always going back to the shelf—when you need it, you can read it instantly, just like the CPU retrieves data from the cache instead of slower main memory.</pre>

### qwen3-4b · Library news

<pre>We’re back in action! Thursday, both doors and reading rooms reopen at 10 am. Computers and printers return. All digital services remain available. Monday–Wednesday: East entrance closes at 8 am; use the west door (ramp available). A mobile library serves Wed from 11 am–4 pm. Bring your card. Book loans due during closure are extended to Friday. Reserve computers at the central branch or pick up slips at the desk.</pre>

## qwen2.5-1.5b command times

[Raw timings](raw/apply153-q2-time.json.gz) · [Log](raw/apply153-q2-time.log.gz)

Times are medians from launch. A paired A/B ratio above one favors B. The order columns split median ratios by which command ran first. Overall divides the sums.

| Prompt | Until | A ms | B ms | Paired A/B | B wins | A first | B first | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU cache | First byte | 679.43 | 595.18 | 1.0516× | 3/4 | 1.0282× | 1.1409× | 1.0739× |
| CPU cache | Exit | 2,550.31 | 2,433.59 | 1.0474× | 4/4 | 1.0641× | 1.0369× | 1.0496× |
| Library news | First byte | 1,848.91 | 1,885.44 | 1.0213× | 3/4 | 0.9631× | 1.0318× | 0.9945× |
| Library news | Exit | 9,069.26 | 8,575.07 | 1.0436× | 4/4 | 1.0275× | 1.1271× | 1.0757× |

Each row below is one launch. Both intervals start before Python runs.

| Pair | Prompt | Setting | First byte ms | Exit ms |
| ---: | --- | --- | ---: | ---: |
| 1 | CPU cache | A | 825.35 | 2,642.21 |
| 1 | CPU cache | B | 848.68 | 2,563.03 |
| 1 | Library news | A | 1,759.76 | 8,813.35 |
| 1 | Library news | B | 1,984.18 | 8,586.91 |
| 2 | Library news | B | 2,074.33 | 8,230.86 |
| 2 | Library news | A | 2,081.21 | 9,841.28 |
| 2 | CPU cache | B | 598.17 | 2,464.24 |
| 2 | CPU cache | A | 755.27 | 2,621.58 |
| 3 | CPU cache | B | 592.18 | 2,402.95 |
| 3 | CPU cache | A | 603.59 | 2,427.08 |
| 3 | Library news | B | 1,786.70 | 8,563.24 |
| 3 | Library news | A | 1,894.36 | 9,065.12 |
| 4 | Library news | A | 1,803.47 | 9,073.40 |
| 4 | Library news | B | 1,735.24 | 8,821.58 |
| 4 | CPU cache | A | 600.70 | 2,479.04 |
| 4 | CPU cache | B | 554.22 | 2,259.39 |

## qwen3-4b command times

[Raw timings](raw/apply153-q3-time.json.gz) · [Log](raw/apply153-q3-time.log.gz)

Times are medians from launch. A paired A/B ratio above one favors B. The order columns split median ratios by which command ran first. Overall divides the sums.

| Prompt | Until | A ms | B ms | Paired A/B | B wins | A first | B first | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU cache | First byte | 1,321.25 | 1,226.79 | 1.0292× | 2/4 | 1.4863× | 1.0156× | 1.2473× |
| CPU cache | Exit | 7,979.47 | 7,096.89 | 1.1192× | 4/4 | 1.1583× | 1.1096× | 1.1297× |
| Library news | First byte | 4,223.95 | 4,359.82 | 0.9701× | 2/4 | 0.9701× | 1.0471× | 1.0011× |
| Library news | Exit | 12,807.57 | 12,419.85 | 1.0310× | 3/4 | 1.0598× | 0.9894× | 1.0229× |

Each row below is one launch. Both intervals start before Python runs.

| Pair | Prompt | Setting | First byte ms | Exit ms |
| ---: | --- | --- | ---: | ---: |
| 1 | CPU cache | A | 2,378.14 | 8,615.88 |
| 1 | CPU cache | B | 1,200.15 | 7,951.46 |
| 1 | Library news | A | 4,331.69 | 12,445.26 |
| 1 | Library news | B | 4,251.35 | 12,270.27 |
| 2 | Library news | B | 4,025.18 | 12,569.43 |
| 2 | Library news | A | 5,146.09 | 13,169.88 |
| 2 | CPU cache | B | 1,253.42 | 7,256.07 |
| 2 | CPU cache | A | 1,337.93 | 7,722.97 |
| 3 | CPU cache | B | 1,123.03 | 6,937.71 |
| 3 | CPU cache | A | 1,082.47 | 8,011.40 |
| 3 | Library news | B | 4,507.60 | 13,039.31 |
| 3 | Library news | A | 3,677.29 | 12,139.51 |
| 4 | Library news | A | 4,116.21 | 13,315.48 |
| 4 | Library news | B | 4,468.29 | 12,046.18 |
| 4 | CPU cache | A | 1,304.58 | 7,947.53 |
| 4 | CPU cache | B | 1,316.45 | 6,445.13 |
