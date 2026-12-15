# Do the unchanged prompt lengths move too?

This exploratory analysis follows the [12-pair server runs](../summary.md). We added it after the unchanged Q8 lengths showed larger median first-token gains than the active lengths. The [table](summary.md) uses the original requests without adding samples or removing slow pairs.

**Q8_0.** The 28–31 token prompts measured 1.0690× for first token. The 15- and 32-token controls measured 1.1254×. Comparing those ratios inside each pair gave a median of 1.0160× for first token and 0.9975× for whole requests. Each exceeded one in six of twelve pairs. These runs give little evidence of a consistent advantage specific to the padded lengths.

**Q4_0 mode 3.** The corresponding within-pair medians were 1.1358× for first token and 1.1305× for whole requests. Each exceeded one in ten of twelve pairs. Launch order mattered. For example, the active whole-request ratio was 1.0362× when off ran first and 1.3095× when on ran first. A fresh replication would help separate that variation from the scheduling change.

## Method

The [checker](check.py) verifies both server score proofs and both complete reports. It then reads each request's raw milliseconds for first token, whole request and server prompt processing. The [underlying values](pairs.json) include the report digests, launch order, summed times and ratios for each pair.

1. For each launch, sum the four active intervals and separately sum the two control intervals. Exclude the warm-up and the English request.
2. Within each pair, divide off time by on time for each group. Call those ratios A and C. Values above one favor on. Compute A/C inside each pair before taking the median. This can differ from dividing the two reported medians.
3. Report the median absolute deviation (MAD) around each ratio's median. Each order column contains six pairs. Order r is the Pearson correlation between the log ratio and an indicator equal to one when off ran first. A positive value means larger log ratios when off ran first. A separate correlation compares log A to log C. A dash indicates zero variance.
4. Round i and round i + 6 have the same prompt order and opposite arm order. Form six such blocks. Enumerate every way to swap the off and on labels in both pairs of a block or leave both unchanged. All 64 assignments retain six launches of each arm first and both arm orders at each prompt ordering.
5. Count assignments where the absolute mean log ratio is at least as large as observed, allowing a numerical tolerance of 10⁻¹⁴. The geometric mean is the exponential of the observed mean log ratio. The sensitivity count concerns this statistic only.

The run order was deterministic. These counts describe sensitivity to changing the labels. They provide no randomized significance test or causal estimate. The two control lengths do different amounts of work and can respond differently to other load. A/C is a diagnostic for timing variation.

## Reproduce

From the repository root with Python 3.11 or later, run the following. No model or binary is required.

~~~bash
d=results/desktop/partial-panels/requests/noise
python3 -BS "$d/check.py"
python3 -BS "$d/test_noise.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~
