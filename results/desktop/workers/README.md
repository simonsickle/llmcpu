# Choosing CPU workers without changing the answer

On this Linux VM the [worker tuner](../../../scripts/tune_workers.py) kept the existing **four unpinned workers** for all three GGUFs. All alternatives were slower on the complete workload. Two models also changed a delivered token sequence when the generation pool changed. The tool rejects a setting on any changed output digest, even if that setting wins a timing comparison.

## Results

Each entry is from three rounds with the same mapped GGUF and bundled CPU binary. The reference column gives median client time in seconds for all three measured requests together. Candidate columns give the median of reference time divided by candidate time in the same round. Values above 1 favor the candidate. The second number counts rounds faster than the reference. The final column lists the prompt lengths at which the generated IDs differed for both alternatives.

| Report | Four unpinned, s | Three masked | Three with four for prompts | Changed outputs |
|---|---:|---:|---:|---|
| [Granite 3.0 1B A400M](worker45-initial_granite-moe.json) | 2.800 | 0.864× (0/3) | 0.908× (1/3) | 509 |
| [Qwen3 0.6B](worker45-initial_qwen3-0.6b.json) | 3.626 | 0.807× (0/3) | 0.905× (1/3) | None |
| [SmolLM2 135M](worker45-initial_smollm2-135m.json) | 1.228 | 0.853× (0/3) | 0.637× (1/3) | 248 |

This was a shared AMD EPYC 9V74 Linux VM with five visible CPUs, three visible L2 sharing groups and a four-CPU quota. The guest reported no thread siblings. The smaller pool used CPUs 0, 2 and 4 (`0x15`). The split setting also allowed a fourth CPU for prompt batches of 128 or more tokens (`0x17`). These are allowed CPU sets. They do not prove actual core placement. The comparison changes both the number of workers and the allowed set. Other processes and CPU quota throttling can also affect the result.

Each trial started a fresh server, warmed it with 32 inputs and four outputs, then generated 16 IDs for each of the 32-, 248- and 509-token prompts. It repeated the warmup after the timed work. Nine server launches per model gave 27 measured requests and 18 controls. Inputs and pool order rotated together. Setup, warmup, final control and hashing were outside the timings. During each launch the tuner compared all streamed IDs with the server-side delivery records by hash. The saved records contain one digest per output. They make no claim about every vocabulary score, general model accuracy or speed on another machine.

The [attention partition study](kv_split/README.md) traces the two changed answers to differences in the way workers combine partial results. Keeping the four-worker partition count restored all checked vocabulary scores in the three-worker trials. On Granite the four-worker launcher still finished sooner.

## Does the choice hold for a longer answer?

We checked a different 58-token prompt with 16 and 64 generated IDs. Two pools ran at both lengths in each of four rounds. Each combination occupied every launch position once. The comparison uses the same mapped files, server and CPU allowance as the initial search. All 48 measured outputs matched their counterparts at the same length. Each longer answer started with the same 16 IDs as its shorter answer.

| Report | 16 IDs, three masked vs four unpinned | 64 IDs, three masked vs four unpinned |
|---|---:|---:|
| [Granite 3.0 1B A400M](worker45-one_granite-moe.json) | 0.832× (1/4) | 0.861× (1/4) |
| [Qwen3 0.6B](worker45-one_qwen3-0.6b.json) | 0.871× (0/4) | 0.926× (1/4) |
| [SmolLM2 135M](worker45-one_smollm2-135m.json) | 1.086× (2/4) | 0.763× (1/4) |

Each entry gives the median paired ratio of four-worker to three-worker wall time and the number of faster three-worker rounds. SmolLM2 is the only case where the shorter answer favored three workers by the median. It won only half the rounds and lost the longer comparison. We kept the four-worker setting for all three models. This test covers a short prompt. It does not resolve the changed outputs on longer inputs in the search above.

## Run on your computer

After building the CPU server, choose a local GGUF. Keep applications competing for the same cores quiet where possible. The tuner creates a temporary private server and prints flags to try. It never writes launcher settings. Use the same weight layout for both the search and subsequent inference. The optional report includes hashes of the server and model files, so a large GGUF takes longer to report.

```sh
python3 scripts/fetch_desktop.py qwen3-0.6b
python3 scripts/tune_workers.py qwen3-0.6b --weights mapped --out local-runs/search.json
python3 scripts/audit_tune_workers.py --model qwen3-0.6b local-runs/search.json
```

The default search uses synthetic text about database queries. It times direct requests with prompt caching disabled. Use `--steps 64` for longer generation. Check your own workload separately with `scripts/local.py` and `--bench 3`. For example, to compare the search's `one_pool` option with the default on two new output budgets, use the same CPU allowance as for the search.

```sh
python3 scripts/confirm_workers.py qwen3-0.6b --weights mapped --candidate one_pool --rounds 4 --out local-runs/confirm.json
python3 scripts/audit_tune_workers.py --model qwen3-0.6b --same-binary local-runs/search.json local-runs/confirm.json
```

Check the `settings` in your search before choosing a candidate. Machines with a single eligible CPU, a measured desktop preset or no usable allowance can have no alternatives. In that case the launcher stays unchanged. The offline auditor requires actual measurements and a complete rotation.

## Search and decision rules

The search starts with the normal launcher. It can test a second worker count, three quarters of the eligible ceiling, one visible sibling per core on Linux, or a separate prompt pool, with a maximum of four settings and 24 workers. Linux trials use the current affinity and visible cgroup quota, favoring separate L2 domains when possible. The launcher checks for placement errors. The tuner also inspects the Linux worker masks after generation. On Windows the generic search compares worker counts. It leaves the existing measured desktop preset alone.

On a different [32-vCPU Xeon guest](../vercel-qwen4/README.md) the Qwen4 35B sweep found 12 workers faster than 8, 16 or 32. On a matching topology with 16 eligible cores and no lower quota the tuner can compare the ordinary eight-worker pool, 16 workers, 12 workers and eight masked workers. The plan is tested with a simulated topology. The three measurements above do not include that machine.

- Two settings use six rounds. Three use three. Both rotate the order of three prompt lengths and the order of the settings. Four settings add a 64-token input and use a four-round order balancing positions and immediate predecessors.
- The tuner requires a complete rotation, no changed IDs, at least two thirds of paired rounds faster, and a median speed ratio above one by more than both 3% and the median absolute deviation of the ratios.
- It rejects a median slowdown over 3% in total wall time, prompt time, generation time or wall time at any input length. Among qualifying alternatives, replacing a simpler option also needs a clear paired gain.
- These are conservative local selection rules. Three rounds cannot establish a universal optimum. Rerun after changing the model, build, weight layout or CPU allowance.

## Check the saved data offline

```sh
python3 -BS scripts/audit_tune_workers.py --same-binary results/desktop/workers/worker45-*.json
python3 -BS scripts/audit_tune_workers.py --require-all-ids --same-binary results/desktop/workers/worker45-one_*.json
```

The audit recomputes the rotation, summaries, rejected settings and selected flags. Add `--require-all-ids` to reject even a disqualified alternative with changed output. It will flag the Granite and SmolLM2 trials above. Reports should retain their original JSON key order.
