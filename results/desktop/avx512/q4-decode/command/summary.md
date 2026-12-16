# One-shot CPU chat with mapped Qwen models

[Method](README.md) · [Commands and intervals](captures.json) · [Launcher patch](release.patch.gz) · [Launch manifest](launch.sha256)

A uses mapped weights. B uses the same file and adds `--tuned-ops`. On Qwen3 4B the preset also requests tuned attention. Each pair of settings must match within its CPU path. The table counts one setting. A length stop means the response reached the 192-token limit.

| Model | CPU path | Log | Prompt | Input IDs | Output IDs | Stop | FP32 scores |
| --- | --- | --- | --- | ---: | ---: | --- | ---: |
| qwen2.5-1.5b | [AVX-512](raw/apply153-q2-check.json.gz) | [Log](raw/apply153-q2-check.log.gz) | CPU cache | 54 | 49 | stop | 7,444,864 |
| qwen2.5-1.5b | [AVX-512](raw/apply153-q2-check.json.gz) | [Log](raw/apply153-q2-check.log.gz) | Library news | 303 | 192 | length | 29,171,712 |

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
