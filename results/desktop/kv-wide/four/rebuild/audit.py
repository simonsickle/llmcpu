"""Check both independent builds and the exact logs of the four-query operator tests."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import check as parent
from check import digest, encode, hashes, ledger, need

BUILDS = {"normal": "linux", "restricted": "desktop-avx2"}
MODES = ("plain", "everything", "fallback")
LOGS = "builds.json.gz"
DOCUMENTS = ("README.md", "audit.py", "full.sh", LOGS, "build.json")


def original():
    work = Path("/dev/shm/full95")
    local = parent.ROOT/"local-runs/slot95"
    fresh = local/"fresh"
    need((HERE/"full.sh").read_bytes() == (local/"full.sh").read_bytes(), "Build driver")
    result = {}
    for name, folder in BUILDS.items():
        need((fresh/(name+"-ok")).is_file(), "Incomplete build")
        binaries = (fresh/(name+".sha256")).read_text()
        for k, h in hashes(binaries).items():
            need(digest((work/"src/build"/folder/k).read_bytes()) == h, k)
        path = work/("guard-"+name)
        guard = {p.name:p.read_text() for p in path.iterdir() if p.suffix in (".sha256", ".log")}
        for k, h in hashes(guard["linked.sha256"]).items():
            need(digest(Path(k).read_bytes()) == h, k)
        run = local/("full.log" if name == "normal" else "full-restricted.log")
        result[name] = dict(binaries=binaries, guard=guard, build=run.read_text(),
                            tests={m:(fresh/(name+"-"+m+".log")).read_text() for m in MODES})
    return dict(sources=digest(ledger(parent.files(work/"src"))), runs=result)


def verify_tests(raw, wide):
    # Each line reports full partial buffers, including guards and unselected chunks.
    expected = {"Paired KV":(180, 50), "Long KV":(270, 100), "Four-query KV":(300, 24)}
    for i in range(4):
        expected[f"KV layout {i}"] = (15, 10)
        expected[f"32/8 KV layout {i}"] = (15, 3)
    for shape in ("32/4", "32/16", "64/8"):
        expected[f"{shape} KV layout 0"] = (15, 0)
    need(set(raw) == set(MODES), "Three runtime modes")
    for mode, transcript in raw.items():
        enabled = wide and mode == "everything"
        lines = [s for s in transcript.splitlines() if " used AVX-512." in s]
        wanted = [f"{k} matched all {n} chunks, {hits if enabled else 0} used AVX-512."
                  for k, (n, hits) in expected.items()]
        need(sorted(lines) == sorted(wanted), "Worker results "+mode)
        need(("Skipped VNNI kernels. AVX2 dispatch checks passed." in transcript) ==
             (not wide or mode == "fallback"), "Instruction control "+mode)
        need("Grouped attention, 832 partial and output tests passed." in transcript, "Grouped control")
    return dict(chunks_per_mode=sum(a for a, _ in expected.values()),
                selected_with_all_flags=sum(b for _, b in expected.values()) if wide else 0)


def verify(data):
    base = parent.verify()
    need(data["sources"] == base["sources_sha256"], "Native sources")
    reference = json.loads(gzip.decompress((parent.HERE/"native.json.gz").read_bytes()))
    need(data["runs"].keys() == BUILDS.keys(), "Two clean builds")
    records = {}
    for name, folder in BUILDS.items():
        wide = name == "normal"
        run = data["runs"][name]
        actions = 225 if wide else 216
        build = run["build"]
        steps = re.findall(r"^\[(\d+)/(\d+)\] ", build, re.M)
        need(steps == [(str(i), str(actions)) for i in range(1, actions+1)], "Ninja actions")
        need("Skipping static instruction checks" not in build and
             f"Build files have been written to: /dev/shm/full95/src/build/{folder}" in build and
             f"PASS {name} complete rebuild" in build and
             "Stock dispatch and single-column replay references passed." in build and
             "build 13171, commit 88405c1af" in build and "GNU 14.2.0" in build, "Build transcript")
        feature, = [json.loads(s) for s in build.splitlines() if s.startswith('{"AVX2":')]
        need(feature["AVX2"] == feature["AVX512_VNNI"] == 1 and
             feature["VNNI_VL"] == feature["VNNI_512"] == int(wide), "Reported dispatch")
        summary = verify_tests(run["tests"], wide)
        guard = run["guard"]
        linked = parent.receipt(guard, parent.PROBES)
        for probe in parent.PROBES:
            log = probe+".log"
            need(guard[log] == reference["checks"][name][log], "Operator comparison "+probe)
        selected = 63 if wide else 0
        need(f"PASS 16 isolated processes, 840 worker chunks, {selected} selected" in build,
             "Isolated probes")
        pins = hashes(run["binaries"])
        programs = ["llama-server", "check-kquants", "check-desktop-logits"]
        if wide:
            programs.extend(["llama-bench", "pack-palette", "fit-screen"])
        libs = ("libggml-base.a", "libggml.a", "libggml-cpu.a")
        need(set(pins) == {"bin/"+p for p in programs} | {"llama/ggml/src/"+k for k in libs},
             "Build outputs")
        for k in libs:
            need(pins["llama/ggml/src/"+k] == linked[k], "Probe link "+k)
        for k in ("partial.cpp", "guard.sh"):
            need(linked[k] == digest((parent.HERE/k).read_bytes()), k)
        for k in ("paired_attention.inc", "prefetch_attention.inc"):
            need(linked[k] == hashes((parent.HERE/"after.sha256").read_text())["tests/"+k], k)
        records[name] = dict(outputs=pins, features=feature, ninja_actions=actions, suites=summary,
                             isolated_chunks=840, isolated_selected=selected, probe=linked["partial"])
    need(records["normal"]["outputs"]["bin/llama-server"] !=
         records["restricted"]["outputs"]["bin/llama-server"], "Different server builds")
    return dict(sources=data["sources"], builds=records, transcript_sha256=digest(encode(data)))


def sums():
    return ledger({k:digest((HERE/k).read_bytes()) for k in DOCUMENTS})


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--record", action="store_true", help="Create once from the original build directories")
    cli.add_argument("--compare", action="store_true", help="Also require the original files on this machine")
    args = cli.parse_args()
    if args.record:
        data = original()
        report = verify(data)
        for k, content in ((LOGS, gzip.compress(encode(data), mtime=0)), ("build.json", encode(report))):
            with (HERE/k).open("xb") as f:
                f.write(content)
        with (HERE/"SHA256SUMS").open("xb") as f:
            f.write(sums())
    need(sums() == (HERE/"SHA256SUMS").read_bytes(), "Checksums")
    raw = json.loads(gzip.decompress((HERE/LOGS).read_bytes()))
    need(encode(verify(raw)) == (HERE/"build.json").read_bytes(), "Build report")
    if args.compare:
        need(raw == original(), "Original files")
    print("PASS clean GCC and AVX2-only builds, six suites, 32 matching operator transcripts")


if __name__ == "__main__":
    main()
