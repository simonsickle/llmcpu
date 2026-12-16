# Reproduce the resident schema comparison

## Source identity

The [build manifest](build.json) pins the original base, both source trees, build transcripts, server and kernel checker, plus the exact proof and timing driver. The [native session](receipts/residentbuild.log.gz) was an incremental Linux build using the pinned llama.cpp b13171 and GCC 14.2.0. The candidate's [seven changed files](driver/native.json) cover the guarded resident path and the earlier column proposal. There are two equivalent source routes.

* Apply [bundle83](source/bundle83.patch.gz) to the recorded base and then the [resident overlay](source/overlay.patch.gz).
* Apply the [combined release patch](source/release.patch.gz) directly to the same base.

The [offline verifier](provenance.py) reconstructs both routes from the [preimages](source/preimages.json.gz) and checks the resulting source bytes. It also applies the [authored patch](source/author.patch.gz) and the [resident-only diff](driver/resident-only.patch.gz) independently. The latter covers the three resident files. The full candidate also needs the other four column-probe files.

The [original build script](receipts/resident.sh.gz) records private staging paths. The commands below use a clean copy. Run them from the root of a full llmcpu checkout containing the recorded base. Use Linux x86-64, Python 3.11 or newer, CMake, Ninja and the desktop build dependencies. The historical server's SHA-256 is pinned for the archive. A new executable may have a different hash.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/document-alignment/resident"
work=$(mktemp -d)
repo="$work/repo"
mkdir "$repo"
git archive "$(cat "$d/receipts/base")" | tar -x -C "$repo"
python3 -BS "$d/provenance.py" --source "$repo" --stage base --materialize "$work/driver"
gzip -dc "$d/source/bundle83.patch.gz" > "$work/bundle.patch"
gzip -dc "$d/source/overlay.patch.gz" > "$work/resident.patch"
(cd "$repo" && git apply --check "$work/bundle.patch" && git apply "$work/bundle.patch")
python3 -BS "$d/provenance.py" --source "$repo" --stage bundle83
(cd "$repo" && git apply --check "$work/resident.patch" && git apply "$work/resident.patch")
python3 -BS "$d/provenance.py" --source "$repo" --stage resident84
(cd "$repo" && JOBS=3 bash scripts/build_desktop.sh && python3 scripts/fetch_desktop.py qwen3-0.6b)
~~~

The [launcher helper digests](driver/launcher.json) and [native preimages](driver/native.json) must match. The harness selects the one-file Qwen3 0.6B Q8_0 model. CPU masks and model fingerprints are checked before capture. The runner records actual prompt IDs and generated IDs. Use only public data.

## Generate new evidence

The driver expects the patch files uncompressed alongside its script, even for an audit. The preceding materialization command reconstructs them in a fresh directory. Use the explicit --repo and --binary options. Three available logical CPUs, 0, 2 and 4, are required. The original experiment ran with OPENBLAS_NUM_THREADS=1.

~~~bash
export OPENBLAS_NUM_THREADS=1
binary="$repo/build/linux/bin/llama-server"
run=(taskset -c 0,2,4 python3 -BuS "$work/driver/pilot.py")
args=(--repo "$repo" --binary "$binary" --server-sha "$(sha256sum "$binary" | cut -d' ' -f1)")
proof="$work/short.json.gz"
clock="$work/time.json.gz"
"${run[@]}" proof --rows 12 --draft probe "${args[@]}" --out "$proof" > "$work/short.log" 2>&1
python3 -BS "$work/driver/pilot.py" audit "$proof"
"${run[@]}" timing --proof "$proof" --draft probe --baseline fresh --rounds 4 \
    "${args[@]}" --out "$clock" > "$work/time.log" 2>&1
python3 -BS "$work/driver/pilot.py" audit "$clock" --proof "$proof"
~~~

The proof includes a fresh 512-token direct control. Every remaining arm uses a 256-token microbatch. The proof and timing commands require distinct, unused output names. Failed live checks write a separate rejection record. The timing command first replays the supplied proof and checks the complete configuration, including the server digest. Use the same build, fixtures and driver throughout.

| Additional proof | Options |
|---|---|
| Repeated, changed and capped requests | `--rows controls --draft probe` |
| Restricted CPU dispatch | `--rows 12 --draft probe --avx2` |
| Longer directory, all four orders | `--rows 24 --draft probe --square` |
| Public model registry | `--rows inventory --draft probe` |
| Both drafters and all four orders | `--rows 12 --draft both --square` |

Replace the first proof options and choose new output names. The timing phase inherits the fixture and dispatch from its proof. The controls cannot be timed. For the 24-row comparison use `--baseline blocks` to compare partial reuse with complete 256-token blocks. Where both drafters were checked, `--draft schema` selects the original row predictor and `--draft probe` enables the early column attempt.

## Maintain the historical archive

[append.py](append.py) accepts completed captures of the pinned historical executable. Keep the name `resident84-<profile>-proof` or `resident84-<profile>-time-<control>`, with optional labels such as `-avx2` or `-square`. Keep the original compressed JSON and the same-stem console together. A timing file requires the exact proof it cites, either already admitted or included in the same append operation. Never rename a rejection to bypass the proof.

~~~bash
python3 -BS "$d/append.py" "$capture_dir" resident84-12-proof resident84-12-time-fresh
python3 -BS "$d/archive.py" --require resident84-12-proof resident84-12-time-fresh
python3 -BS "$d/test_archive.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

Omit the capture stems to collect all complete report pairs in a finished directory. The collector checks existing raw hashes, rejects conflicting copies and validates the full proposed set before publishing new records. It regenerates the ledger, report and checksums. The archive contains public synthetic questions and the actual model registry. Neither the weights nor the executables are stored here.
