# Prefix window command comparisons

[Results](summary.md) · [Report identities](manifest.json) · [Fixed-output score check](../scores/README.md)

The measured CLI receives the same 18,721 input bytes for each launch. It handles eight questions about three editions of a staff directory. Both commands use one mapped CPU slot, three workers, a 2,048-token context and an eight-token generation cap. Both use `--reuse-prefix`. The candidate adds `--prefix-window 8`. Each pair must return identical stdout bytes in input order, including all response text, token counts and stop reasons.

The smoke pair runs chat formatting and records no times. A full comparison starts eight complete commands in AB, BA, BA, AB order. A is input order and B uses the window. Raw inputs and chat templates have separate results. The command clock includes launch, model loading, prompt processing, generation, output and shutdown. Hashing before each launch can warm the OS page cache. The client writes and reads concurrently. Every cumulative time ends at the pipe read containing the final newline of that answer, so several answers can share a timestamp. Look for any increase in early-row latency alongside the total time.

## Check recorded commands

Use Python 3.11 or later from the repository root. These commands verify the input fixture, original command and server digests, capture hashes, output bytes, launch order, console logs and timing arithmetic. Raw-mode prompt counts must match the separate fixed-output study. The CLI reports retain text and counts. The fixed-output study checks IDs and scores.

~~~bash
commands=results/desktop/batching/prefix-blocks/window/commands
python3 -BS "$commands/archive.py"
python3 -BS "$commands/test_archive.py"
python3 -BS "$commands/test_window.py"
python3 -BS "$commands/report.py" "$commands/raw/"*.json --check "$commands/summary.md"
~~~

Pass `--complete` to the archive checker to require both models in all three modes. To append original captures, pass `--add` and their JSON paths with matching same-stem log files alongside. Existing reports cannot be replaced.

## Repeat the commands

Start with the [measured client export](../README.md#rebuild-the-measured-client). The original [command driver](run.py) and [validator](audit.py) allow a new executable hash and pin the command and fixture by default. Run one check at a time in the same shell.

~~~bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
out="$work/command-replay"
mkdir "$out"
python3 -BS "$commands/archive.py" --stdin > "$work/questions.jsonl"
python3 -BS "$commands/archive.py" --commands > "$work/run-commands.sh"
source "$work/run-commands.sh"
python3 -BS "$commands/report.py" "$out/"*.json --server-sha "$server_sha" --out "$work/commands.md"
~~~

The generated script passes `--questions "$scores/questions.py"` so that the two studies share one exact fixture. Each JSON and console transcript uses a fresh path.
