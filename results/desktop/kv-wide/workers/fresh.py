"""Keep a local build's library and checker pins separate from the archived results."""
import argparse
from pathlib import Path
import subprocess
import sys

import archive as a
from archive import m, r, eq, need, HERE

STAGE = m.BASE/"workers"
GUARD = Path("build/kvwide65")
CHECKER = "build/upstream/bin/check-desktop-logits"
BINARY = Path("build/kvmulti70")
SOURCES = m.PROBE/"source.sha256"


def edit(raw, old, new):
    need(raw.count(old.encode()) == 1, "Unexpected source near "+old)
    return raw.replace(old.encode(), new.encode())


def recipe(files):
    # The measured Python controller verifies the historical run before
    # borrowing its prompt IDs. Preserve that verification and its old pins.
    # Only the C++ link inputs and new replay's provenance move to a new build.
    old = m.c.derive.make()
    eq(r.sha(old), m.derive.PARENT, "Parent source changed")
    fresh = "".join(f"{h}  {path}\n" for path, h in sorted(files.items())).encode()
    build = (HERE/"build.sh").read_bytes()
    check = b'sha256sum -c "$d/inputs.sha256" "$p/static.sha256"'
    need(build.count(check) == 2, "Missing pre/post link checks")
    build = build.replace(check, b'sha256sum -c "$d/fresh.sha256"')
    build = edit(build, "build/kvdirect65/direct.cpp", '"$d/direct.cpp"')
    raw = (HERE/"multi.py").read_bytes()
    raw = edit(raw, m.PINS["build.sh"], r.sha(build))
    raw = edit(raw, 'return ids, dict(drivers=drivers, inputs=inputs, libraries=r.hashes(PROBE/"static.sha256"),',
               f'''need(r.digest(HERE/"fresh.sha256") == "{r.sha(fresh)}", "Changed local receipt")
    local = r.hashes(HERE/"fresh.sha256")
    for path, expected in local.items():
        need(r.digest(ROOT/path) == expected, "Changed local source or binary "+path)
    libraries = {{name: local[name] for name in r.hashes(PROBE/"static.sha256")}}
    return ids, dict(drivers=drivers, inputs=local, libraries=libraries,''')
    raw = edit(raw, "info.update(env=", f'info.update(binary="{files[CHECKER]}", env=')
    raw = edit(raw, "r.digest(checker) == r.UPSTREAM", f'r.digest(checker) == "{files[CHECKER]}"')
    return {"build.sh": build, "multi.py": raw, "direct.cpp": old, "fresh.sha256": fresh,
            "derive.py": (HERE/"derive.py").read_bytes(), "inputs.sha256": (HERE/"inputs.sha256").read_bytes()}


def payload():
    need(Path.cwd() != m.ROOT, "Use an independent source export")
    archived = a.original()
    files = r.hashes(SOURCES)
    for name, h in files.items():
        eq(r.digest(Path(name)), h, "Wrong source or header "+name)
    # The original native guard must have been run against the local libraries.
    guard = r.hashes(GUARD/"inputs.sha256")
    for name, digest in guard.items():
        eq(r.digest(Path(name)), digest, "Guard build input changed "+name)
    for name in archived["libraries"]:
        files[name] = guard[name]
    for name, digest in r.hashes(GUARD/"drivers.sha256").items():
        eq(r.digest(m.PROBE.parent/"native"/name), digest, "Guard driver changed "+name)
    for name, digest in r.hashes(GUARD/"binary.sha256").items():
        eq(r.digest(GUARD/name), digest, "Guard binary changed "+name)
    for name in (m.PROBE.parent/"receipts/guard").glob("*.log"):
        if name.name != "session.log":
            eq(r.digest(GUARD/name.name), r.digest(name), "Wrong guard outcome "+name.name)
    files[str(GUARD/"kvwide.o")] = r.digest(GUARD/"kvwide.o")
    files[CHECKER] = r.digest(Path(CHECKER))
    files[str(STAGE/"direct.cpp")] = m.derive.PARENT
    out = {STAGE/k: value for k, value in recipe(files).items()}
    data = r.read((m.PROBE.parent/"sources.json").read_bytes())
    history = {p: h for p, h in archived["inputs"].items() if p.startswith("results/")}
    for name, h in data["files"].items():
        if name.startswith("probe/"):
            history[str(m.BASE/name)] = h
    for path, digest in history.items():
        raw = (m.ROOT/path).read_bytes()
        eq(r.sha(raw), digest, "Archived source changed "+path)
        out[Path(path)] = raw
    return out


def prepare():
    files = payload()
    need(not STAGE.exists(), "Use a fresh export")
    for path, data in files.items():
        if path.exists():
            need(path.read_bytes() == data, "Wrong existing input "+str(path))
    for path, data in files.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(data)
    print("Prepared", STAGE, "using independent build receipts")


def compare(directory):
    pairs = a.load()
    need(pairs, "Missing historical captures")
    files = payload()
    for path, data in files.items():
        need(path.read_bytes() == data, "Different local copy "+str(path))
    binary = r.hashes(BINARY/"binary.sha256")
    drivers = r.hashes(BINARY/"drivers.sha256")
    eq(binary, {"multi": r.digest(BINARY/"multi"), "multi.cpp": a.GENERATED}, "Wrong link")
    eq(binary["multi.cpp"], r.digest(BINARY/"multi.cpp"), "Wrong worker source")
    eq(drivers, {k: r.sha(files[STAGE/k]) for k in (*m.PINS, "multi.py")}, "Wrong local driver")
    for label, (raw, _, _) in pairs.items():
        path = directory/(label+".json")
        args = [sys.executable, "-BS", STAGE/"multi.py", "audit", "--out", path]
        if label.endswith("-time"):
            args.extend(("--proof", directory/(label.removesuffix("-time")+"-check.json")))
        subprocess.run(args, check=True)
        actual = r.read(path.read_bytes())
        need(path.with_suffix(".log").read_bytes() == a.canonical_log(actual), "Wrong local log")
        eq(actual["build"]["executable"], binary["multi"], "Wrong local executable")
        baseline = r.read(raw)
        for key in ("settings", "headers"):
            eq(actual[key], baseline[key], "Different replay "+key)
        for left, right in zip(actual["records"], baseline["records"], strict=True):
            # Host clocks, context switch counts and parked ticks need not
            # repeat. The audit checks them against the original constraints.
            for name in ("prefix", "seed", "score", "scores", "top", "hits", "base", "mode", "pair", "place"):
                eq(left.get(name), right.get(name), "Changed "+name+" in "+label)
        for left, right in zip(actual["upstream"], baseline["upstream"], strict=True):
            eq(left, {**right, "binary": r.digest(Path(CHECKER))}, "Different upstream stream")
    print("PASS independently rebuilt worker inputs, references, selected IDs and FP32 digests")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "commands", "compare"))
    p.add_argument("--reports", type=Path, default=Path("replays"))
    args = p.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "compare":
        compare(args.reports)
    else:
        need(args.reports == Path("replays"), "Generated commands write to replays/")
        for label in sorted(a.load()):
            cpus, phase = a.REPORTS[label]
            proof = f" --proof replays/{label.removesuffix('-time')}-check.json" if phase == "time" else ""
            print(f"taskset -c {cpus} python3 -BuS {STAGE}/multi.py {phase} --cpus {cpus} --work {BINARY}"
                  f"{proof} --out replays/{label}.json > replays/{label}.log 2>&1")


if __name__ == "__main__":
    main()
