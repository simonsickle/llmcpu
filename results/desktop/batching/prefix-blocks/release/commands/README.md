# Reusing a staff directory in the JSONL command

[Measurements](summary.md) · [Machine-readable summary](summary.json) · [Record manifest](manifest.json) · [Raw records and console logs](raw/)

The comparison changes one flag. A uses `--recompute-prefix` and B uses `--reuse-prefix`. Both run the same one-slot CPU client with mapped weights, a 2,048-token context, 256-token microbatches and three workers on Linux guest CPUs 0, 2 and 4. The model receives independent greedy requests with an eight-token cap and natural stops. A JSONL line records a complete answer. Output agreement alone does not establish factual accuracy, token identity or FP32 equality.

The two untimed chat launches check the first two questions, a short unrelated question and a repeat of the first. The raw and chat timing workloads each use all eight questions about the same fictional directory. Raw uses the original text. Chat applies a new template to each question independently. Each full trial runs four pairs in AB, BA, BA and AB order. Only records listed in the manifest contribute results.

The whole-command timer starts immediately before launching the CLI and ends after process exit. It includes Python startup, model loading, tokenization, the first uncached request, the remaining requests, output and shutdown. The wrapper hashes the model, server, scripts and fixtures outside each timed interval. This can warm the OS file cache. The command records no per-answer arrival times. Timing results for the two input modes remain separate.

## Check without a model

Use Python 3.11 or newer in this directory. The archive pins the original `reuse51` launcher profile. The checker requires a JSON file and its console log for every record. It reconstructs stdout bytes from the retained answers, verifies every reported digest and recalculates the paired statistics independently. The final line of each console log includes the original JSON digest. Neither the original stdout streams nor a separate kernel trace are archived. The CLI itself validates prefix credit against tokenized input at runtime.

~~~sh
sha256sum -c SHA256SUMS
python3 -BS archive.py
python3 -BS test_archive.py
python3 -BS test_commands.py
python3 -BS report.py raw/*.json --profile reuse51 --check summary.md
python3 -BS report.py raw/*.json --profile reuse51 --json --check summary.json
~~~

Use `archive.py --complete` to require both models and all three workloads, six records in total. Without the option, both smoke checks are still required and any completed timing records are verified.

## Repeat the commands

Use a separate Linux checkout with the measured client and local model files. The server was built with b13171 from llmcpu base `567c6bc0affd2f3d119ff825d5f53a2afa337cdfc2daf71ee19b6ce4a003b54a` plus the single-slot prefix changes. The tested tree identifier was `b2cf57b44f8e70604fcce09ec79be3a0d795bfe62eff2f7fdb7ca69b9c0ffcae`. The client SHA-256 is `4e60ae6060c8387d88383401314d800800dc498f138e526e9c4d3b2cfe400547`. The [summary](summary.json) contains the complete script and fixture fingerprints.

Set `source` to the absolute path of that checkout. Its `results/desktop/batching/prefix-blocks/scenarios.py` and `results/desktop/document-alignment/staff.csv` must match. The bundled executable lookup checks `build/desktop/bin` first, then `build/linux/bin`. A rebuild can have a different executable hash. Validate a fresh run against its own expected digest. Keep fresh files out of the archive.

~~~bash
set -euo pipefail
study="$PWD"
binary="$source/build/desktop/bin/llama-server"
if [[ ! -f "$binary" ]]; then binary="$source/build/linux/bin/llama-server"; fi
server_sha=$(sha256sum "$binary" | cut -d' ' -f1)
work=$(mktemp -d)
out="$work/commands"
mkdir "$out"
export OPENBLAS_NUM_THREADS=1
python3 -BS "$study/archive.py" --commands > "$work/replay.sh"
source "$work/replay.sh"
python3 -BS "$study/report.py" --server-sha "$server_sha" --profile reuse51 "$out"/*.json
~~~
