# Why the Granite timing run stopped

[Excluded attempts](summary.md) · [Original controller](../study/timing.py) · [Original overlap check](../study/clockcheck.py)

The [eight-slot test](../study/README.md) starts four requests on Granite. When the short request in slot 2 ends, the same client sends a replacement. For the test to measure a replacement during generation, at least one other slot must have delivered its first token before the replacement was sent and its last token after the replacement delivered its first token.

Attempt 119 failed in the second pair on the original eight-slot scheduler, `pool8`. Slot 2 sent the replacement about 84 ms after the barrier. The earliest other response started delivering tokens about 136 ms after the barrier. The replacement arrived too early to meet the test condition.

Attempt 124 failed in the third pair on the same scheduler. The replacement went out about 73 ms after the barrier. The earliest other response started about 124 ms after the barrier.

The controller stopped at the first failed check each time. Both attempts were excluded in full, including the three earlier launches in attempt 119 and the five in attempt 124. Each retry started from pair one with the same six pairs, software, inputs and overlap requirement. The [paired comparison](../study/summary.md) uses complete runs only. Its results describe requests with the required overlap.

## Replay offline

From the project root, run the following with Python 3.11 or newer.

~~~sh
d=results/desktop/batching/eight/gaps/attempts
python3 -BS "$d/check.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

The [verifier](check.py) replays the [original score check](../study/raw/gap62-rows-granite-full-v3.json.gz), validates the earlier launches against it, and requires the unchanged checker to reject the final launch for the recorded reason. It independently checks the timing inequalities. Attempt numbers identify recording sessions. The compressed JSON files and console logs retain the failed attempts as recorded.
