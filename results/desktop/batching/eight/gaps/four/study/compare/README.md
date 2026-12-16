# Where do the serial CPU references differ?

Within every included profile the [four-slot study](../summary.md) matched its one-slot reference on all output IDs and complete score-row digests. Here both sides use one slot. Each comparison changes only the weight layout or the selected CPU instruction set.

The 49 distinct inputs comprise one probe, 32 fixed requests on occupancy masks, eight boundary requests and eight natural chats. The 512-cell reference contains them all. The shorter context and repeated probes were verified separately and count only once here.

| Model | Profile change | Changed replies | Probe | Masks | Boundary | Chats | Changed FP32 rows / compared | At position 256+ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| qwen3-0.6b | auto · repack → mapped | 0/49 | 0/1 | 0/32 | 0/8 | 0/8 | 0/344 | 0/22 |
| granite-moe | auto · repack → mapped | 6/49 | 1/1 | 2/32 | 0/8 | 3/8 | 316/316 | 22/22 |

A changed FP32 row means the SHA-256 of the full vocabulary vector differs. That tells us nothing about the size of the numerical change. Only rows with identical prior token histories are compared, including the decision for the first different ID. Later rows are excluded. The last column restricts that comparison to zero-based context positions of 256 or more.

## First different outputs

The output step is zero-based within the reply. The score position counts from the first prompt token. Arrows follow the profile order above. Fixed-length requests ignore EOS. Chat lengths include the sampled EOS where present.

### granite-moe · auto · repack → mapped

[First capture](../raw/four64-granite-repack-auto-scores.json.gz) · [Second capture](../raw/four64-granite-mapped-auto-scores.json.gz)

| Request | First changed score position | First changed ID step | IDs | Lengths | Stops |
|---|---:|---:|---|---|---|
| warm-0 | 8 | 1 | 6793 → 16360 | 2 → 2 | fixed |
| mask-07-0 | 9 | 0 | 34244 → 30 | 6 → 6 | fixed |
| mask-14-2 | 11 | 0 | 331 → 19719 | 6 → 6 | fixed |
| math | 20 | 0 | 36 → 38 | 9 → 2 | eos → eos |
| names | 18 | 0 | 51 → 35 | 8 → 8 | limit → limit |
| days | 20 | 2 | 358 → 48851 | 7 → 7 | limit → limit |

A reply difference includes any changed generated ID. For chats it also includes a different text digest or stop reason. This comparison does not rank answer quality.

Run the following from the repository root with Python 3.11+. The JSON output includes per-request changed positions and the first differing score hashes for changed answers.

~~~sh
d=results/desktop/batching/eight/gaps/four/study/compare
python3 -BS "$d/test_compare.py"
python3 -BS "$d/compare.py" --check
python3 -BS "$d/compare.py" --json
~~~
