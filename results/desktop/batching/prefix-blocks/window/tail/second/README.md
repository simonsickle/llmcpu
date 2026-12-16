# Avoiding additional work before answer two

[Paired command timings](summary.md) compare a full window of eight with a final partial window of 16 on both models. The tables include time to each answer and time to process exit.

This alternative to the unrestricted final-window planner keeps the first response immediate and forbids adding any new request ahead of the second answer. It maximizes saved prompt tokens under that restriction. It changes only a final partial window discovered by the existing bounded read. Every full window, including a full window ending at EOF, uses the same fixed-endpoint planner as before.

## Model results

Each model ran six controls on a mapped CPU server with three workers. The unrestricted and protected candidates chose the same order for this particular fixture. The complete per-launch records matched, including every input digest, sampled ID, pre-sampling score digest, cache trace, finish state and output byte. The second answer could be emitted after four completed requests instead of six. This identifies a service position. No elapsed time is inferred from it.

| Model | Full window of 8 | Final windows of 9 and 16 | Fixed FP32 values per launch | Natural FP32 values per launch | Reports |
|---|---:|---:|---:|---:|---|
| Granite 1B A400M | 5,120 hits | 5,376 hits | 3,145,920 | 2,998,455 | [JSON](raw/tail63-second-proof-granite-moe.json.gz) · [Log](raw/tail63-second-proof-granite-moe.log) |
| Qwen3 0.6B | 5,120 hits | 5,376 hits | 9,723,904 | 9,723,904 | [JSON](raw/tail63-second-proof-qwen3-0.6b.json.gz) · [Log](raw/tail63-second-proof-qwen3-0.6b.log) |

Each hit is one reused prompt token. The [earlier unrestricted study](../README.md) documents the eight interleaved questions, score controls and natural EOS comparison. The [archive checker](archive.py) verifies these original bytes against their [manifest](manifest.json) and the earlier packed reports, including the unchanged full-window control.

## Exact credit

For each pair define their overlap as the number of consecutive shared **nonterminal** 256-token blocks from the start. Let S be the overlap of the first and last inputs and H the overlap of the first two inputs. Let U be the unrestricted maximum, the sum of group size minus one over all proper block prefixes.

* For a depth strictly greater than max(S,H), the first row's prefix group contains neither the second nor the last row. Every optimal fixed-endpoint order must serve that group contiguously, starting with the first row. All those requests were already ahead of the second answer.
* At each depth strictly greater than H and at most S, the group contains the first and last rows and excludes the second. Moving the former last request ahead of the second would violate the rule. At least two runs of this group are necessary. The upper bound is therefore U − max(0,S − H) blocks.
* The candidate finishes the deepest available matches. While the second row is still outstanding, it selects that row as soon as no remaining match exceeds S. If H exceeds S, the normal earliest-ordinal tie rule selects it immediately after all deeper matches. This visits the mandatory initial group, then starts a fresh traversal among the remaining rows with the second row first. Only the groups with depths in (H,S] split, each exactly twice. The construction achieves the bound.

The second answer never has more requests ahead of it than in the old fixed-endpoint optimum. It also cannot require more evaluated prompt tokens through that point. Removing an intermediate request from a path cannot increase prefill work. The direct overlap of its neighbors is at least the smaller of their two overlaps with the removed request. Any lost credit is bounded by the larger overlap, which is strictly shorter than the removed prompt. Restrict the old path up through answer two to the retained requests. The candidate serves this reduced set with all possible hits through that answer.

This is an accounting guarantee. Input buffering, Python cost, variable CPU throughput and load can affect elapsed time. Later answers can still wait longer.

## Offline evidence

[oracle.py](oracle.py) independently enumerates every order with the first input fixed on 625 four-row layouts and four nested examples of six or seven requests. For each layout it intersects the predecessor sets of all optimal fixed-endpoint orders and checks every feasible candidate against that stronger restriction. [layouts.py](layouts.py) tests all 560 orders of three document groups with multiplicities 3, 3 and 2 and the same overlap structure as the public eight-row fixture. This rule accrued 260 extra cache blocks over the fixed-endpoint planner across all arrangements, advanced the second answer in 100 and preserved its rank in 460. There were zero new predecessors.

The [patch](candidate.patch.gz) targets the unmodified window62 queue and adds [tests](candidate/tests/test_prefix_tail.py). The pre-existing full-window tests remain unchanged. The [source receipt](candidate.json) identifies each preimage and resulting file, along with the SHA-256 of the decompressed patch. The independent live proof collector uses the same raw inputs and settings as the unrestricted experiment, including the full width-eight control and partial widths 9 and 16. The protected planner and unrestricted planner choose the same orders for this fixture because H and S are both one block.

~~~bash
w=results/desktop/batching/prefix-blocks/window/tail/second
repo=local-runs/index-check/window62
python3 -BS "$w/prepare.py" --repo "$repo"
gzip -dc "$w/candidate.patch.gz" | patch --batch --dry-run --fuzz=0 --directory="$repo" -p1
(cd "$w" && sha256sum -c SHA256SUMS)
python3 -BS "$w/archive.py"
python3 -BS "$w/oracle.py"
python3 -BS "$w/oracle.py" --nested
python3 -BS "$w/layouts.py"
PYTHONPATH="$repo/scripts" python3 -BS "$w/candidate/tests/test_prefix_tail.py"
for model in qwen3-0.6b granite-moe
do
    for case in proof negative time
    do
        python3 -BS "$w/test_proof.py" "$model" "$case"
    done
done
~~~

## Fresh data

Use the [original or rebuilt window62 checkout](../../rebuild/README.md#rebuild), mapped model and server with AVX-512 VNNI on logical CPUs 0, 2 and 4. Use a fresh output directory. The time command requires a verified protected proof from the same binary and scripts.

~~~bash
set -e
out=$(mktemp -d)
sha=$(sha256sum "$repo/build/linux/bin/llama-server" | cut -d' ' -f1)
export TMPDIR=/dev/shm OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for model in qwen3-0.6b granite-moe
do
    taskset -c 0,2,4 python3 -BuS "$w/collect.py" proof "$model" --repo "$repo" \
        --server-sha "$sha" --out "$out/tail63-second-proof-$model.json"
    python3 -BS "$w/collect.py" check --server-sha "$sha" --out "$out/tail63-second-proof-$model.json"
    taskset -c 0,2,4 python3 -BuS "$w/collect.py" time "$model" --repo "$repo" \
        --server-sha "$sha" --proof "$out/tail63-second-proof-$model.json" --out "$out/tail63-second-time-$model.json"
    python3 -BS "$w/collect.py" check --server-sha "$sha" --proof "$out/tail63-second-proof-$model.json" \
        --out "$out/tail63-second-time-$model.json"
done
~~~
