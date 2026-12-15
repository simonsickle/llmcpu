"""Archive exact evidence from the GPT-OSS 512-cell integrated prefix study."""
import argparse
from contextlib import nullcontext
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

import cases
from cases import a, HERE
import gate

BUILD = HERE / "build-inputs"
RAW = HERE / "raw"
FILES = ("README.md", "source.json", "archive.py", "cases.py", "study.py", "gate.py", "recovery.py",
         "timing.py", "test_integrated.py")
ORDER = ("quick", "aligned", "edges", "limits", "recovery", "directory", "chat", "final")
FIRST = "40087e06838d8a0fc79d864e1e1aef3bac6b8c39d5e8235f9a941380e1e0b89a"


def source_inputs(checkout=None, export=None):
    data = {key: (BUILD/key).read_bytes() for key in ("base", "tree", "binaries.sha256")}
    for key in ("base", "tree"):
        a.need(data[key] == (gate.SOURCE[key] + "\n").encode(), "Release revision " + key)
    a.need(data["binaries.sha256"].split() == [gate.SERVER.encode(), b"build/ossblocks58/llama-server"],
           "Binary receipt differs")
    for key, expected in gate.SOURCE["patches"].items():
        data[key] = gzip.decompress((BUILD/(key+".gz")).read_bytes())
        a.need(sha256(data[key]).hexdigest() == expected,"Changed " + key)
    if checkout is not None:
        for name, pin in gate.SOURCE["files"].items():
            a.need(sha256((checkout/name).read_bytes()).hexdigest() == pin, "Source differs " + name)
    if export is not None:
        export.mkdir()
        for name, raw in data.items():
            with (export/name).open("xb") as out:
                out.write(raw)


def existing():
    return {p.relative_to(HERE).as_posix():p.read_bytes() for p in RAW.iterdir()}


def hashes(files, table):
    data = {**files, "summary.md": table, **{n: (HERE/n).read_bytes() for n in FILES}}
    data.update({p.relative_to(HERE).as_posix(): p.read_bytes() for p in BUILD.iterdir()})
    return "".join(f"{sha256(raw).hexdigest()}  {name}\n" for name,raw in sorted(data.items())).encode()


def transcript(name, digest, doc):
    m, result = doc["meta"], doc["result"]
    lines = [f"Pinned {m}"]
    label = f"local-runs/mx18/{name}.json {digest}"
    if m["timed"]:
        lines.append(f"VERIFIED {label} {json.dumps(result['summary'],sort_keys=True)}")
    else:
        for run in doc["launches"]:
            for i,row in enumerate(run["rows"]):
                lines.append(f"{run['arm']} {i} {len(row['payload']['prompt'])} {row['counts']} "
                             f"{row['final']['stop_type']} {row['text_sha256'][:12]}")
        verdict = "PASS" if result["passed"] else "REJECT"
        lines.append(f"{verdict} {label} {json.dumps(result,sort_keys=True)}")
    return ("\n".join(lines)+"\n").encode()


def review(files, complete=False, only=None):
    names = sorted({Path(path).stem for path in files})
    a.need("ossblocks58-quick" in names and set(files) == {f"raw/{name}.{ext}" for name in names for ext in ("json","txt")},
           "Unpaired records")
    proofs, times = {}, {}
    for name in names:
        a.need(re.fullmatch(r"ossblocks58-[a-z0-9_-]+",name), "Report name")
        raw = files[f"raw/{name}.json"]
        pin = sha256(raw).hexdigest()
        if name == "ossblocks58-quick":
            a.need(pin == FIRST, "Changed first control")
        doc = a.parse(raw)
        m = doc["meta"]
        scenario = m["scenario"]
        a.need(scenario in ORDER, "Unknown scenario")
        if not m["timed"]:
            a.keys(doc, "meta inputs launches result")
            if only is None or name in only:
                profile = nullcontext()
                if scenario == "recovery":
                    import recovery
                    profile = recovery.profile()
                with profile:
                    a.equal(gate.evaluate(doc,a.FIXTURE),doc["result"],"Different proof result " + name)
            dest = proofs
        else:
            a.keys(doc, "meta inputs launches result protocol")
            dest = times
        a.need(scenario not in dest, "Duplicate scenario")
        dest[scenario] = (name,pin,doc)
        a.need(transcript(name,pin,doc) == files[f"raw/{name}.txt"],"Changed console " + name)
    for scenario,(name,_,doc) in times.items():
        if only is not None and name not in only:
            continue
        import timing
        _,proof_pin,scores = proofs[scenario]
        a.need(scenario in ("directory","chat") and scores["result"]["passed"] and
               min(scores["result"]["cache_n"][1:])>0,"Missing passing natural proof")
        protocol = dict(proof_sha256=proof_pin,protocol_sha256=sha256((HERE/"timing.py").read_bytes()).hexdigest(),
                        order=list(timing.ORDER))
        a.equal(timing.evaluate(doc,scores,protocol,a.FIXTURE),doc["result"],"Changed timing result")
    if complete:
        a.need(set(ORDER[:-1]) <= set(proofs) and "directory" in times, "Missing planned evidence")
    return proofs,times


def links(name):
    return f"[JSON](raw/{name}.json) · [console](raw/{name}.txt)"


def table(proofs, times):
    lines = ["# GPT-OSS one-slot checks on the original SWA ring", "",
             "Each score check compares the same server with its guard disabled, enabled with fresh prefill "
             "and enabled with prefix reuse. Score counts are for one reference arm. Cache counts are for "
             "the reuse arm in request order. A passing comparison includes every delivered ID, visible text, "
             "stop reason, expected hit and full 201,088-value FP32 score digest.", "",
             "| Case | Inputs | IDs | EOS stops | FP32 values | Reused IDs | Result | Records |",
             "| --- | ---: | ---: | ---: | ---: | --- | --- | --- |"]
    for scenario in ORDER:
        if scenario not in proofs:
            continue
        name,_,doc = proofs[scenario]
        result = doc["result"]
        cached = ", ".join(map(str,result["cache_n"]))
        verdict = "Pass" if result["passed"] else "Reject"
        lines.append(f"| {scenario} | {len(result['lengths'])} | {sum(result['outputs'])} | {result['eos']} | "
                     f"{result['scores_per_reference']:,} | {cached} | {verdict} | {links(name)} |")
    if not times:
        lines.extend(["","This subset contains correctness evidence only."])
    for scenario in ORDER:
        if scenario not in times:
            continue
        name,_,doc = times[scenario]
        lines.extend(["",f"## {scenario} paired timings","",links(name),"",
                      "Four independent pairs, alternating recompute first, reuse first, reuse first, recompute first. "
                      "Time columns give separate medians in seconds. Ratios give the median of the four recompute "
                      "times divided by their paired reuse times. MAD is the median absolute deviation of these ratios.",
                      "","| Phase | Recompute s | Reuse s | Ratio | Wins | MAD | Recompute first | Reuse first |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for phase, s in doc["result"]["summary"].items():
            title = phase.replace("_"," ").capitalize()
            lines.append(f"| {title} | {s['recompute_s']:.3f} | {s['reuse_s']:.3f} | {s['paired_ratio']:.3f}× "
                         f"| {s['wins']}/4 | {s['mad']:.3f} | {s['recompute_first']:.3f}× | {s['reuse_first']:.3f}× |")
    return ("\n".join(lines)+"\n").encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--add",nargs="+",type=Path,help="Add new JSON captures with sibling logs")
    p.add_argument("--source",type=Path,help="Verify source file pins in this export")
    p.add_argument("--manifest",type=Path,help="Extract original build receipts to a new directory")
    p.add_argument("--complete",action="store_true")
    args = p.parse_args()
    files = existing()
    previous = (HERE/"summary.md").read_bytes()
    a.need(hashes(files,previous) == (HERE/"SHA256SUMS").read_bytes(), "Changed package")
    source_inputs(args.source)
    additions, names = {}, set()
    for path in args.add or []:
        a.need(path.suffix == ".json", "Expected JSON report")
        for ext,original in (("json",path),("txt",path.with_suffix(".log"))):
            key = f"raw/{path.stem}.{ext}"
            a.need(key not in files and key not in additions, "Existing record")
            additions[key] = original.read_bytes()
        names.add(path.stem)
    files.update(additions)
    summary = table(*review(files,args.complete,names or None))
    if additions:
        # On incremental imports existing inputs are already pinned. A
        # subsequent plain invocation replays every archived comparison.
        digest = hashes(files,summary)
        for key,data in additions.items():
            with (HERE/key).open("xb") as out:
                out.write(data)
        (HERE/"summary.md").write_bytes(summary)
        (HERE/"SHA256SUMS").write_bytes(digest)
    else:
        a.need(summary == previous, "Changed summary")
    if args.manifest:
        source_inputs(export=args.manifest)
    print(summary.decode(),end="")


if __name__ == "__main__":
    main()
