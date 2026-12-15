# Testing reuse inside the last 256-token prompt chunk

**Qwen3 0.6B matched the fresh reference on all 26 proposed cuts in the quick and edge tests.** The AVX-512 VNNI run covered 78 generated IDs and 11,851,008 FP32 values per arm. The 19 edge cuts also matched a separate restricted AVX2 reference on all 57 rows. These checks compare each ISA with its own reference.

**Granite rejected all 26 proposed cuts.** Its AVX-512 VNNI run changed 78 of 78 score rows, including all 74 positions with identical input and generated history. Two requests changed all three generated IDs and their text. Fresh seed controls matched throughout. Granite needs the original complete-block guard.

A 79-query to 63-query diagnostic changed all three Qwen score rows despite identical generated IDs and text. Three of four outside-rule edge cases changed scores and one changed the answer on each Qwen build. The [table](summary.md) separates proposed cuts, outside-rule diagnostics and uncached controls. [Original records and hashes](manifest.json) include rejections.

This is a correctness study on the [previously built CPU server](../window/rebuild/README.md). The released 256-token guard stays unchanged. Both arms used the server's original cache implementation, with the cache disabled for the fresh reference and enabled only on selected requests in the other arm. No elapsed times or throughput claims come from these reports.

## Question and setup

The [original one-document study](../release/summary.md) saved complete 256-token prompt blocks. Reusing the entire common prefix instead changed 56 FP32 score rows on each model. A partial final chunk can cross a CPU arithmetic threshold even when all matched prompt IDs and absolute positions remain correct.

At llama.cpp b13171, [the CPU tile configuration](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cpu/common.h#L9-L10) sets the query tile to 64. The [flash-attention path](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cpu/ops.cpp#L9640-L9719) can switch to a different reduction below that width. Mapped Q8_0 products in [matrix.cpp](../../../../../src/desktop/matrix.cpp) can also consume groups of 16 input columns. Granite routes individual positions to experts. A different number of tokens can change the work grouped per expert and whether [a group reaches the eight-row threshold](../../../../../src/desktop/fold_routes.inc). These observations motivate the comparison. The traces do not identify a single kernel as the cause of a mismatch.

The proposed rule starts with the eligible complete-block prefix. Any extra credit must end inside the **same final chunk** of both prompts. Both original final chunks must lie on the same side of the 64-query threshold. If both have at least 64 positions, leave at least 64 in each. Otherwise leave at least 16. Round the extra credit down to a multiple of 16, excluding the last prompt token and all generated tokens. The original complete-block cut is the fallback.

[The fixture generator](gate.py) reconstructs token arrays from the [published release](../release/raw/) and places a first differing token at each desired cutoff. This makes the server's ordinary longest-prefix match stop at a known position without changing the runtime. The quick and edge inputs are synthetic arrays derived from public text. They isolate arithmetic effects. The directory profile instead evaluates the original second directory question at each cutoff, changing one token of its predecessor when necessary.

| Profile | Requests per arm | Output budget | Cases |
|---|---:|---:|---|
| quick | 12 | 3 | Four fresh seeds, seven proposed hits and one deliberately crossed regime |
| edges | 31 | 3 | Lengths 32–512, exact boundaries, growing and shrinking inputs, missed thresholds and one-query diagnostic |
| directory | 6 | 8 | Complete-block cutoff, proposed or out-of-rule cutoff, and ordinary longest-prefix cutoff |

The [collector](probe.py) starts one server per arm with mapped model weights, one 2,048-position F16 KV stream, 256-token microbatches, greedy host sampling, seed 1, EOS masked and three CPU workers on guest CPUs 0, 2 and 4. The restricted AVX2 configuration uses its separately identified binary with both VNNI and AVX-512 disabled. Each ISA is compared against its own reference.

Every reported comparison checks input identity, actual cache count, ordered slot views and positions, full-vocabulary FP32 SHA-256, sample IDs, server delivery, text and finish state. A digest mismatch does not quantify the numerical difference. Scores after different sampled histories can refer to different contexts. The same-history count includes the decision that first changed an ID. The slot view trace describes a server batch and does not measure individual kernel timing.

## Verify offline

From the repository root with Python 3.11 or newer, run the following commands. Verification accepts an accurately recorded rejection. An inconsistent report, missing marker, mismatched console or changed verdict fails the check. To recover the original JSON bytes use `--extract` with a new directory. To limit the replay to one capture pass `--only partial64-quick-granite-moe`, for example.

~~~bash
d=results/desktop/batching/prefix-blocks/partial
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/archive.py"
python3 -BS "$d/test_probe.py" granite-moe
python3 -BS "$d/test_probe.py" qwen3-0.6b
~~~

## Repeat the score controls

Use the [window62 Linux export](../window/rebuild/README.md#rebuild) and its original launcher helpers. Keep the local GGUFs in that checkout's models directory. Give the script the exact executable hash for a rebuild. Use a fresh output path for every invocation.

~~~bash
d=results/desktop/batching/prefix-blocks/partial
out=$(mktemp -d)
repo="$work"
binary="$repo/build/linux/bin/llama-server"
sha=$(sha256sum "$binary" | cut -d' ' -f1)
export TMPDIR=/dev/shm OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
model=granite-moe
profile=quick
taskset -c 0,2,4 python3 -BuS "$d/probe.py" run "$model" --profile "$profile" \
    --repo "$repo" --server "$binary" --server-sha "$sha" --out "$out/$profile-$model.json"
python3 -BS "$d/probe.py" check --server-sha "$sha" --out "$out/$profile-$model.json"
~~~

Repeat for `qwen3-0.6b` or another profile. For restricted execution use the AVX2 test binary and its own hash, adding `--avx2` on both commands. The live runner and its single-report checker return 0 for the configured checks passing, 1 for a rejected candidate comparison and 2 for invalid evidence. A profile consisting only of controls cannot establish any positive admission claim.
