# Prefix windows on both Linux CPU builds

The ordinary AVX-512 VNNI and restricted AVX2 servers ran the same eight [directory questions](../scores/questions.py) in three modes. Both models reproduced every original prompt ID, generated ID, response text and FP32 score digest in the [earlier window study](../scores/README.md). The planner reused **4,352 additional prompt tokens** over input-order reuse on each queue. These records test correctness. They contain no latency measurements.

| Model | Input tokens | Fresh evaluated | Input-order reuse evaluated | Window evaluated | FP32 values per policy and build |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B Q8_0 | 8,708 | 8,708 | 7,940 | 3,588 | 9,723,904 |
| Granite 1B A400M Q4_K_M | 9,606 | 9,606 | 8,838 | 4,486 | 3,145,920 |

Each policy generates eight IDs per request, 64 per model and build. Across both models and both builds that covers 256 output positions and 25,739,648 FP32 values per policy, counting repeated settings. One digest covers one complete vocabulary vector. The comparison uses the prior fresh server output for this fixture. It does not establish an independent upstream llama.cpp comparison.

| Recorded run | Standard server | AVX2 test server |
| --- | --- | --- |
| Qwen3 0.6B | [Report](raw/window62-avx512-q3.json.gz) · [Log](raw/window62-avx512-q3.log) | [Report](raw/window62-avx2-q3.json.gz) · [Log](raw/window62-avx2-q3.log) |
| Granite | [Report](raw/window62-avx512-granite.json.gz) · [Log](raw/window62-avx512-granite.log) | [Report](raw/window62-avx2-granite.json.gz) · [Log](raw/window62-avx2-granite.log) |

## What the check exercises

All three arms use one CPU slot, a 2,048-token context, a 256-token microbatch, mapped weights and the same three logical CPUs. The extra score flags emit the exact slot, starting position, output width, FP32 hash and delivered ID at every step. EOS is suppressed to keep the work equal. The [ordinary command study](../commands/) covers natural stopping separately.

* Fresh uses the original queue order without the block policy. Every request recomputes its prompt.
* Blocks uses `--reuse-prefix` and input order. The cache counts are 0, 256, 0, 0, 256, 0, 0 and 256.
* Window adds `--prefix-window 8`. Execution order is Amina, Jacob, Ingrid, Vera, Willem, Clara, Fatima and Bruno. The cache counts are 0, 1,024, 1,024, 0, 1,024, 0, 1,024 and 1,024. The client still emits responses in the original order.

For both reusable modes, the harness invokes the candidate's argument parser, queue, prefix planner and output restoration. It supplies the separately instrumented server and replaces the completion transport so it can request exactly eight streamed token IDs and all score hashes. It verifies the actual server executable and worker affinity, launch arguments, CPU controls and slot markers. The fresh arm directly calls the same queue in recompute mode with block support disabled.

The [offline gate](gate.py) also reconstructs each prefix cut, checks full input and output histories, verifies the maximum possible fixed-endpoint credit of 5,120 tokens and compares every request against the pinned earlier records. The restricted build disables VNNI and AVX-512. Its expected operation markers come from the [earlier AVX2 release checks](../../release/rebuild/). Only the kernel marker list is reused from that separate workload. Each score comparison uses the eight original window questions.

As a separate check, [the tests](test_rebuild.py) enumerate all 720 permutations of the six middle requests from the archived prompt IDs. For each model, exactly eight orders reach 5,120 cached tokens. The selected order is one of them.

## Check without models

From this directory with Python 3.11 or newer, run the following commands.

```bash
python3 -BS check.py --complete
python3 -BS test_rebuild.py
sha256sum -c SHA256SUMS
```

The [manifest](manifest.json) records source and binary identities, compressed and expanded report hashes, logs and summaries. The archives require the neighboring window scores and release controls from this repository. The [original launcher](receipts/run.sh) retains its original workspace paths for provenance.

## Rebuild

The CPU binaries came from the ordinary Linux and AVX2 test builds at `522acd69fb19095d27988436a9ba377ac66cd4097f841fdd26bf48eebe56a384`. The candidate combines the [recorded client base](receipts/base) and the [window patch](../00-window.patch.gz). The client base and server revision have identical native source. The staged [tree](receipts/tree), [Git diff](receipts/staged.patch.gz), [test log](receipts/python.log) and [server digests](receipts/servers.sha256) identify the checked inputs. The staged diff adds Git index lines and hunk labels to the same two file changes. The client suite ran 353 tests, with four skipped.

Start in a checkout containing this report. Use Linux x86-64, b13171, AVX-512 VNNI, logical CPUs 0, 2 and 4 and the [desktop build prerequisites](../../../../../../DESKTOP.md). The export below keeps source changes out of the active checkout. Use the existing pinned model files in the export's models directory or run the fetch commands.

```bash
set -euo pipefail
study="$PWD/results/desktop/batching/prefix-blocks/window/rebuild"
work=$(mktemp -d)
base=$(cat "$study/receipts/base")
native=16d732493d79e5ccf27426a20f26af883122ba75028c95f53ec258b0e8e67606
test "$(git rev-parse "$base:src/desktop")" = "$native"
test "$(git rev-parse 522acd6:src/desktop)" = "$native"
git archive "$base" src scripts tests Makefile | tar -x -C "$work"
cd "$work"
gzip -dc "$study/../00-window.patch.gz" > window.patch
git apply --check window.patch
git apply window.patch
echo "640232b623dffd21e227b379975645f4283c82b4faeea154c78dd93168e30b56  scripts/batch_prompts.py" | sha256sum -c -
echo "4a04dc495a1188fd122b1ff57a176eb73357be99d7b6bbdaa129b332937f0d92  tests/test_prefix_window.py" | sha256sum -c -
bash scripts/build_desktop.sh
bash scripts/build_desktop.sh --offline --test-avx2
python3 scripts/fetch_desktop.py qwen3-0.6b
python3 scripts/fetch_desktop.py granite-moe
bash "$study/repeat.sh" "$work" "$work/replays"
```

[The repeat script](repeat.sh) hashes both new servers and passes their identities explicitly. Each run must use a fresh output path. The paired checker requires both independently identified builds, both model aliases and all three arms. Any difference in history, score digest, output, launch or cache accounting stops the check.
