# Sampling GPT-OSS scales for a register lookup

In the larger sample, a 16-entry table for E8M0 exponents **116–131** covered 2,297 of 2,304 four-row tiles. A table for 112–127 missed 296 tiles, all in down projections. A 32-entry table for 112–143 covered every sampled tile. The [results](summary.md) describe a static sample of the GGUF. They establish neither coverage of every weight nor a speed gain.

The [mapped kernel](../../../src/desktop/mxrows_512.inc) uses a 256-entry table of exact half-scale FP32 values. A candidate could keep 16 entries in a ZMM register, subtract 116 from the exponent and index with VPERMPS. Accumulating the OR of those differences and testing bits 4–7 of each low byte detects any miss, including unsigned underflow. If a tile fails, the original kernel must recompute all four rows before any results are published. This keeps exceptional exponents such as 0, 1 and 255 valid.

## Cost of a miss

Let q be the fraction of tiles with a miss and c be the time for one provisional tile including its range checks, divided by the ordinary time. If each failed tile then needs a complete ordinary replay, the expected relative cost is c + q. That gives a break-even speed ratio of 1/(1−q) for the provisional kernel. At 7 misses in 2,304 tiles that threshold is 1.003047×. This approximation assumes equally expensive tiles. Replaying hot weights may be cheaper. Setup, branch prediction, memory traffic and register pressure may outweigh fewer scalar table reads. A measured speed claim would need a separate benchmark.

## What was sampled

The inspector reads the [pinned GPT-OSS 20B file](../../../scripts/fetch_desktop.py) as little-endian GGUF v3. It checks the file size, tensor names, bounds, dimensions and types for 24 layers × 3 expert projections. The SHA-256 recorded for the full model is the expected identity from the repository. The inspector hashes the parsed directory and sampled positions and bytes. It does not hash the entire model.

Each 2,880-row expert is divided into 45 ordinary singleton tickets of 64 rows. The [four-stream loop](../../../src/desktop/mxrows_512.hpp) pairs row i with rows i+16, i+32 and i+48 inside a ticket. Each row has 90 blocks of 17 bytes. A tile fails a proposed window when any of its 360 exponent bytes falls outside the interval. The inspector counts observed tile failures directly. It never assumes the 360 scales are independent.

The pilot chooses four experts per layer and two tiles per expert per role. The larger sample chooses one tile per role across all 32 experts in each layer. A deterministic hash chooses experts and a position in each equal-sized stratum of the 720 available tiles. Roles use the same relative row positions. The verifier checks that the two schedules have no overlapping tiles. The sampler searches all contiguous 16- and 32-entry ranges in both samples, preferring fewer failed tiles, then fewer missed scales, then an upper endpoint closest to 127, then a lower starting point. The 116–131 result is exploratory. Neither sample follows an actual prompt's routing frequencies.

## Replay

Run the offline checks with Python 3.11 or newer from the repository root. The verifier validates file identities, sampling geometry, aggregate histograms, range counts and the displayed table. A byte-for-byte check of the sampled model data requires the separate GGUF replay below.

~~~bash
D=results/desktop/mxfp4-scales
(cd "$D" && sha256sum -c SHA256SUMS)
python3 -BS "$D/verify.py"
~~~

The original reader commands ran on Linux with CPU 1. For a fresh inspection, put the pinned file in models/gpt-oss-20b or pass --file to each command. The commands below leave the archived reports untouched. Substitute an available CPU if necessary.

~~~bash
D=results/desktop/mxfp4-scales
fresh=$(mktemp -d)
taskset -c 1 python3 -BS "$D/sample.py" > "$fresh/pilot.json"
taskset -c 1 python3 -BS "$D/sample.py" --seed 165 --experts 32 --tiles 1 > "$fresh/refine.json"
cmp "$D/raw/pilot.json" "$fresh/pilot.json"
cmp "$D/raw/refine.json" "$fresh/refine.json"
~~~

Each pass reads a 16 MiB prefix followed by scattered reads of 3,525,120 bytes for the pilot or 14,100,480 bytes for the larger sample. The filesystem can fetch more pages. Run separately from cold-start measurements.
