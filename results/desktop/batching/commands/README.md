# How long does the whole JSON Lines command take?

Four slots cut median paired elapsed time by about **25% on Qwen3 0.6B** for eight short chat requests. Granite finished in about 2.1 seconds with either one or four slots. This test includes starting the process, loading the GGUF, formatting prompts, generating replies, writing the ordered JSON lines and stopping the process.

| Model | Slots | Median seconds | Paired speed vs one | Faster runs out of six |
|---|---:|---:|---:|---:|
| [Granite 3.0 1B A400M](commands45-granite.json) | 1 | 2.087 | 1 | — |
| | 2 | 2.085 | 1.048× | 4 |
| | 4 | 2.090 | 0.979× | 2 |
| [Qwen3 0.6B](commands45-q3.json) | 1 | 3.103 | 1 | — |
| | 2 | 2.614 | 1.179× | 5 |
| | 4 | 2.311 | 1.326× | 6 |

The [runner](commands.py) launches the public client with a UTF-8 queue on standard input. It uses all six orders of one, two and four slots. The paired speed is the median of one-slot wall time divided by the matching time in the same round. The host was the same AMD EPYC 9V74 Linux VM as in the [fixed-work server test](../README.md). All runs used three workers, guest CPUs 0, 2 and 4, 256 positions per slot, repacked weights, the model's chat template and ordinary stopping. The OS file cache was left alone. These are fresh launches with potentially warm file pages. The fixed-work test uses different prompts and excludes launch costs.

All 18 commands per model returned the **same output bytes** as their first one-slot command, including line order, IDs, text, stop reasons and token counts. The eight Granite requests used 150 prompt tokens and 67 generated tokens, with five natural end-of-sequence stops. Qwen used 179 prompt tokens and generated 79, with four such stops. The records preserve each model's responses. These checks measure consistency. Granite answered “Two.” when asked for two plus two, and several replies hit their output caps. For comparisons of every pre-sampling score, see the separate [server controls](../batch44/README.md).

## Reproduce

Run from the repository root with Python 3.11 or later, the current Linux CPU build and the two local GGUFs. The first two commands work offline without the weights or server. For live runs, adapt both the CPU list and the mask together. Use a fresh output file.

```sh
d=results/desktop/batching/commands
python3 -BS "$d/test_commands.py"
python3 -BS "$d/commands.py" --check "$d/commands45-granite.json" "$d/commands45-q3.json"
mkdir -p local-runs
taskset -c 0,2,4 python3 -B "$d/commands.py" granite-moe --threads 3 --mask 0x15 --out local-runs/commands-granite.json
taskset -c 0,2,4 python3 -B "$d/commands.py" qwen3-0.6b --threads 3 --mask 0x15 --out local-runs/commands-q3.json
```
