# Does interleaving help the Qwen3 4B server?

[Measurements](summary.md) · [Raw capture hashes](captures.json) · [Native build](../build.json) · [Previous paired kernel](../../README.md)

Four adjacent query heads use one key/value head. With interleaving, a worker computes both pairs of scores on a block of up to 48 visible rows, updates their separate softmax state, then computes both pairs of values on the same block. In the original layout, a worker finishes an entire range for the first pair before returning to those rows for the next pair. Both paths use the same AVX-512 two-head arithmetic.

## Design

Each path keeps its own Linux server on CPUs 0, 2 and 4. The servers share a read-only mapping of the same Qwen3 4B Instruct 2507 Q4_K_M GGUF. They have separate 4,096-token FP16 caches. Only one request runs at a time. The client checks prompt counts, CPU masks, dispatch, response bytes and streamed IDs. Each time measurement allows at most one tick of aggregate CPU activity across all parked servers. Per-server resident memory includes shared pages and should not be summed to estimate physical memory.

| Label | Kernel | Traversal | Prefetch | Phase |
| --- | --- | --- | --- | --- |
| Control | Default | Ordinary | Off | Check |
| Pair | Paired | Entire range per pair | Off | Both |
| Hint | Paired | Entire range per pair | Both pairs | Both |
| Tile | Paired | Both pairs per block | Off | Both |
| Both | Paired | Both pairs per block | First pair in a block | Both |

Every paired arm sets `LLMCPU_KV512=1`. Tile and Both add `LLMCPU_KV512_INTERLEAVE=1`. Hint and Both add `LLMCPU_KV512_PREFETCH=1`. The second interleaved pair always uses the unhinted kernels because it accesses the same rows. Pair versus Tile isolates interleaving with hints disabled. Hint versus Both tests interleaving together with suppression of duplicate prefetches when hints are enabled. Comparisons across the table use the same executable and worker placement.

## Score and timing checks

The first check sends four requests per server. It prefills 2,048 directory IDs, branches at 2,049, extends the original directory to 3,584 and branches at 3,585. The exact cache credits are 0, 2,048, 2,048 and 3,584. The client compares all 68 FP32 vocabulary vector hashes across five paths, covering 10,331,648 scores per path. The two aligned prompts also reproduce the exact 34 score vectors and greedy IDs from the [earlier comparison](../../../raw/kvbench65-check-qwen3-4b.json.gz). The optional AVX2 check compares the same five paths with wide dispatch disabled. It requires no AVX-512 or VNNI marker.

The timing command requires the original automatic score proof and repeats its checks on the four paired paths with score logging disabled. The default control contributes no timing data. Each server handles 20 requests, including eight warm replays at each of the two branch lengths. Each arm occupies every position twice in eight rotations. Each ordered pair is adjacent twice and runs in each relative order four times. The primary measurement spans delivery of the first token through the seventeenth token, covering 16 singleton steps. Loading and initial input processing are outside that interval. The raw reports also include server, prompt, first-token and whole-request timing.

## Offline verification

From the repository root, use Python 3.11 or newer. These checks require no model or executable.

~~~bash
d=results/desktop/kv-wide/four/tiles/serve
python3 -BS "$d/test_four.py" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat on Linux

Use an otherwise idle AVX-512 VNNI host with CPUs 0, 2 and 4 available. Set `repo` to the candidate source export containing `build/linux/bin/llama-server` and `models/qwen3-4b/Qwen3-4B-Instruct-2507-Q4_K_M.gguf`. Commands write to an empty temporary directory. Run them serially.

~~~bash
set -euo pipefail
d=results/desktop/kv-wide/four/tiles/serve
sha=$(sha256sum "$repo/build/linux/bin/llama-server" | cut -d' ' -f1)
export TMPDIR=${TMPDIR:-/tmp}
out=$(mktemp -d)
check=$out/tile96-mapped-check
fallback=$out/tile96-mapped-avx2-check
time_run=$out/tile96-mapped-time
args=(--repo "$repo" --server-sha "$sha" --pins "$d/after.sha256")
run=(taskset -c 0,2,4 python3 -BuS "$d/four.py")
python3 -BS "$d/test_four.py" --source "$repo" -v
"${run[@]}" check "${args[@]}" --out "$check.json" >"$check.log" 2>&1
"${run[@]}" check "${args[@]}" --avx2 --out "$fallback.json" >"$fallback.log" 2>&1
"${run[@]}" time "${args[@]}" --proof "$check.json" --out "$time_run.json" >"$time_run.log" 2>&1
audit=(python3 -BS "$d/four.py" audit "${args[@]}")
"${audit[@]}" --out "$check.json" | cmp - "$check.log"
"${audit[@]}" --avx2 --out "$fallback.json" | cmp - "$fallback.log"
"${audit[@]}" --proof "$check.json" --out "$time_run.json" | cmp - "$time_run.log"
~~~

For a new archive, put the two drivers, both tests and this README under an empty `serve` beside the native `build.json` and `after.sha256`. The collector takes the server digest and eight source hashes from those records and checks the raw bytes and logs.

~~~bash
python3 -BS "$d/collect.py" --initialize --add "$check.json"
python3 -BS "$d/collect.py" --add "$fallback.json" "$time_run.json" --complete --require avx2
python3 -BS "$d/collect.py" --complete --require avx2 --compare "$out"
~~~
