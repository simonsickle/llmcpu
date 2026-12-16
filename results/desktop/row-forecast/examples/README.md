# Giving a small model one worked example

[Results](summary.md) · [Prompts](examples.py) · [Capture hashes](captures.json)

In the [first experiment](../json/summary.md), both models got the CSV right but omitted names from Python output. Even direct decoding started the Python statements with `print("City: Paris")`. This follow-up changes the wording, specifies the number of lines and gives the exact first line. It tests whether those changes together help with the other 15 lines. It cannot isolate the effect of any one change.

A [preliminary check](../boundary/README.md) caught an input boundary error. A colon immediately before the line break introducing the example made the splice parser treat that example as part of the data. We changed that colon to a period in both prompts. The server and verification checks stayed the same.

Both requests ask for 16 Python statements in input order. The original data begins with `print("Paris: Amina")`. The second list uses different names and cities, beginning with `print("Boston: Alice")`. Only the first line appears in each prompt. The grade checks all 16 statements, their order and a natural stop. One final newline is optional. The tests compare text and never run the generated Python.

Use the [same build](../json/README.md#repeat-on-linux) with either `original` or `new`. From the repository root on Linux, try the following command.

~~~bash
d=results/desktop/row-forecast/examples
prompt=$(python3 -BS "$d/examples.py" question --case original)
LLMCPU_Q4_GEMV4=1 python3 scripts/local.py qwen3-4b "$prompt" \
    --draft splice --draft-tokens 127 --threads 3 --ctx 2048 --steps 256 --weights mapped
~~~

The [driver](examples.py) reuses the [original protocol](../json/records.py). The raw keys `csv` and `code` now identify the original and new Python tasks, respectively. The same three settings use direct decoding, original splice and JSON splice. Every proposal goes through target verification. Within each CPU path, the driver requires identical prompt and output IDs, text and stop reasons. The score comparison covers 151,936 FP32 values at each delivered position. Its grade is separate from conformity to the requested format.

Timing uses all six launch orders. Each runs both tasks with a fresh prompt evaluation, alternating which task comes first. Request times include prompt evaluation and generation on a running server with three CPU workers. Compare settings on the same request. A prompt change can affect both the input length and how many tokens the model writes.

## Check the captures

Run the following commands at the repository root with Python 3.11 or newer. The [collector](collect.py) pins the original launch and requires the identical server executable for these measurements. Add `--complete` to require both models, both diagnostic paths and all timings. Use `--history` with Git history to check the original source and patch.

~~~bash
set -euo pipefail
d=results/desktop/row-forecast/examples
(cd "$d" && sha256sum --quiet -c SHA256SUMS)
python3 -BS "$d/test_examples.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat the measurements

Follow the [original Linux build steps](../json/README.md#repeat-on-linux) through creation of `server`, keeping `s` and `w` and the three source manifests. Use a fresh directory. For the launch and audit steps set `d="$PWD/results/desktop/row-forecast/examples"` and replace `records.py` with `examples.py`, and `json196-` with `examples298-` in output names. Keep the other arguments and CPU affinity. A locally rebuilt executable can have a different hash. The driver checks it against your fresh launch record.
