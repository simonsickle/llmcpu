# Timing the selected correct requests

These two workloads are narrower than the [all-field checks](README.md). The 12-row Name and City pair was the original two-question smoke workload. The 24-row Name case tests the one column that Qwen3 0.6B returned correctly at that size. These selections support comparisons on known-correct requests. They cannot measure overall extraction accuracy.

| Study | Questions per mode in each rotation | Prefix saved | New prompt IDs in each cached request | Delivered IDs | Complete FP32 scores checked per mode before timing |
|---|---|---:|---:|---:|---:|
| [short](runs/roster45-both-short.json) | Name, then City on 12 rows | 128 | 115 | 51 + 52 | 15,649,408 |
| [name24](runs/roster45-both-full.json) | Name on 24 rows | 256 | 150 | 121 | 18,384,256 |

The reference files have an overall **FAIL** because they also cover fields with incorrect answers. The [timing validator](time_audit.py) first checks each entire raw report and its SHA-256. It then requires a strict pass on every selected question, including full decision-vector equality across the four modes. Only the selected fields are eligible for timing. Both full reports and all failed fields remain in the [archive](evidence.md).

## Protocol

Each server handles one question. Direct and Schema start fresh. Cache and Combined create separate checkpoint stores for each rotation. In both studies the Name time includes creating the state, writing it and answering the question. In `short`, City starts a new server, verifies the checkpoint, restores it and answers a different question about the same reference. The `name24` case has no later restore to repay the initial save.

The four modes occupy each position once. City reverses the order in the same rotation. Four rotations require 32 launches for `short` and 16 for `name24`. An eight-rotation study repeats this schedule twice.

| Rotation | Name | City in short |
|---:|---|---|
| 1 | Direct, Cache, Combined, Schema | Schema, Combined, Cache, Direct |
| 2 | Cache, Schema, Direct, Combined | Combined, Direct, Schema, Cache |
| 3 | Schema, Combined, Cache, Direct | Direct, Cache, Combined, Schema |
| 4 | Combined, Direct, Schema, Cache | Cache, Schema, Direct, Combined |

The runner pins the mapped Qwen3 model by SHA-256 before launching. It uses the ordinary native server with the score hooks disabled. It retains delivery IDs only long enough to hash them. The test-only delivered-ID and verification events run in all applicable timed paths. Each answer must match the reference’s templated input hash, full delivery hash, visible text hash, natural finish, ordered values, verification widths, acceptance counts and source events. A checkpoint must match its expected save or restore, size, token count and prefix hash. A changed worker pool or file stops the run. The journal preserves each completed launch, including a failed comparison. A failed run has no published speed summary.

Timing starts at entry to the launcher and ends after the final streamed answer. Setup is the interval to server readiness. Request time covers chat alone. Time after the first ID subtracts the first output latency from request wall time. The visible metric uses the first non-whitespace text. Template reinspection, score-reference validation, shutdown and report serialization are outside these intervals. New processes can see a warm OS page cache. There is no eviction or durable-write guarantee. The temporary checkpoint folder is on the filesystem containing the output report. Use a disk-backed output path to study file-based reuse.

## Reproduce

Follow the [Linux setup](reproduction/README.md#linux-setup) in a separate native-probe source copy with the published launcher patch. The commands below use the same shell variables and the **native** binary, with no second context hook. All other dependencies are included here or in the identified public source revision. Use new output names and run the studies separately.

~~~bash
timed=(taskset -c 0,2,4 python3 -Bu "$R/time_roster.py")
"${timed[@]}" short --rounds 4 --binary "$B/bin/llama-server" --out "$out/time-short.json"
"${timed[@]}" name24 --rounds 4 --binary "$B/bin/llama-server" --out "$out/time-name24.json"
python3 -BS "$R/time_audit.py" "$out/time-short.json" "$out/time-name24.json"
~~~

The [runner](time_roster.py) uses the same [synthetic workload](slot_scores.py) and temporary checkpoint layout as the correctness checks. It stores only fixed labels, digests, dispatch evidence, counts and elapsed times. The offline validator checks each timing against its launch journal. For an exported report without the journal, use `--detached`. A journal present alongside the report must always agree.

For each rotation divide the control’s duration by the candidate’s duration. The short total first adds Name and City within the same rotation, then divides the two sums. The median ratio and number of wins include every rotation. Report setup, first visible text, completion and the short total separately. A faster restore can coexist with a slower two-question total. Keep the single-question case separate.
