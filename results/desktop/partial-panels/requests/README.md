# Paired short-prompt CPU server check

[Server results](summary.md) · [Independent scores](../scores/README.md) · [Native tests](../native/README.md) · [Candidate](../release.patch.gz)

This Linux experiment compares two launches of one server binary on mapped Qwen weights. Only the candidate model's padding switch changes. Each comparison uses three workers with access to CPUs 0, 2 and 4, one slot, a 4,096-token context, a 512-token microbatch limit and zero GPU layers. AVX-512 VNNI is required. The server runs offline with prompt reuse, checkpoints, startup warm-up and speculative decoding disabled.

| Model | Switch | Tested paths |
| --- | --- | --- |
| Qwen3 0.6B Q8_0 | `LLMCPU_Q8_TAIL` | 0 versus 1 |
| Qwen2.5 1.5B Q4_0 | `LLMCPU_Q40_TAIL` | 0 versus 3, or a separate check of 0 versus 1 or 2 |

Q4 mode 1 pads ordinary projection panels. Mode 2 pads the long down projection. Mode 3 enables both. Each setting needs its own score proof and distinct output paths.

## Requests and verification

One four-token warm-up precedes every sequence. Six warm text requests use the query-log fixtures from `scripts/bench_desktop.py`. Four have 28, 29, 30 and 31 input tokens. The 15- and 32-token prompts are unchanged controls. One final English geography question uses the first deterministic prefix that produces 28–31 input IDs, or the bare question if none matches. The report records the candidate lengths and the final response. Every request generates four greedy tokens, even past EOS, to keep work equal. The English fixture measures a short completion and makes no answer-quality claim.

The score pass turns on slot-level FP32 hashing before the first request and checks both arms at every sampled position. It verifies 32 × 151,936 values by SHA-256 per arm, including the warm-up and the initial prediction of each request. The recorded server proofs also link to the [independent checker](../scores/scores.py) and its matching pilot report by digest. That check uses a separate workload and executable. A server pair compares the two schedules in the candidate build.

The runner compares input and stream IDs, text digests, token counts, delivery traces, CPU masks, weight layout and kernel markers. The two controls precede the first active prompt during the score pass. Each padding site logs only its first use in a process. The marker must occur after every preceding delivery and before the first ID on the first eligible prompt. Q8 requires the partial-prompt marker. Q4 requires the ordinary padded marker, padded x2, or both according to mode. The complete rotation puts each active length first among eligible requests. A site that has already logged cannot establish additional dispatches in that process.

A timing pass checks the exact bytes of its score proof, model and executable, and repeats the same answers without score tracing. The pilot makes one pair and reports no performance summary. A full run uses two blocks of six matched pairs. Each of the six query lengths occupies each position once per block. Every directed adjacency appears once. The second block reverses the arm order for each corresponding pair. The geography request always runs last.

Time to first token ends at the first streamed token. Wall time ends at stream completion. Prompt time comes from the server. The aggregate for active lengths sums the four request intervals in each launch before dividing off time by on time within each pair. The two controls form a separate aggregate. The geography request and initial warm-up are excluded from both. A reported ratio above one favors padding.

## Run

Use Python 3.11 or later and the [Linux desktop build dependencies](../../../../DESKTOP.md#linux-x86-64). The [manifest](sources.sha256) identifies the patched inputs and shared helpers. Run these commands from the repository root.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/partial-panels/requests"
out=$(mktemp -d)
src="$out/src"
mkdir "$src"
git archive 16acdd0e92cbfbad84db082af128b3660edfa7e621400ada35d5638a1afe9517 \
    scripts src/desktop tests | tar -x -C "$src"
gzip -dc "$d/../release.patch.gz" | patch -d "$src" -p1
python3 -BS "$d/archive.py" --source "$src"
(cd "$src" && JOBS=3 bash scripts/build_desktop.sh)
bin="$src/build/linux/bin"
model=qwen3-0.6b
python3 "$src/scripts/fetch_desktop.py" "$model"
run=(taskset -c 0,2,4 python3 -BuS "$d/run.py" "$model" --repo "$src" --bin-dir "$bin")
"${run[@]}" --scores --out "$out/scores.json" > "$out/scores.log" 2>&1
"${run[@]}" --pilot --proof "$out/scores.json" --out "$out/pilot.json" > "$out/pilot.log" 2>&1
"${run[@]}" --complete --proof "$out/scores.json" --out "$out/complete.json" > "$out/complete.log" 2>&1
~~~

For Q4, use `qwen2.5-1.5b-q4-0` and a fresh directory. For a single Q4 path add `--mode 1` or `--mode 2` to the run array. To link an existing independent score report, add `--logits "$report" --checker "$checker"` to the score command. Retain the console logs, including any failed attempts.

## Offline checks

These commands check the published measurements, including independent report hashes, console logs and recomputed summary tables. Run them from the repository root. No GGUF or server is needed.

~~~bash
d=results/desktop/partial-panels/requests
python3 -BS "$d/archive.py"
python3 -BS "$d/test_archive.py"
python3 -BS "$d/test_study.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

The archive accepts complete JSON and log pairs by passing `--add` and the original JSON paths. It refuses replacement. Pass `--complete` to require both 12-pair primary series. For separate runs from the preceding shell example, use the report verifier directly.

~~~bash
python3 -BS "$d/study.py" "$out/scores.json"
python3 -BS "$d/study.py" "$out/pilot.json" --proof "$out/scores.json"
python3 -BS "$d/study.py" "$out/complete.json" --proof "$out/scores.json"
~~~

The tests use synthetic events without a model, network request or native process. The report verifier requires the measured scripts and checks their stored identities. Reproducing the actual execution requires a fresh run.
