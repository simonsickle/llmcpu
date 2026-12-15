"""Check and extend the historical Granite singleton scheduling reports."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import study
from study import HERE, need

# Keep the original controls immutable even when adding subsequent scope runs.
PILOT = {
    "decode54-smoke-repack": "566dfd8589fdef2bf4441ef74d95f96e5c7745575aa5c011e950f90987c7a135",
    "decode54-smoke-mapped": "2059380c385b1994d9a72f9bf8ed7c0bbec9039936ba0648767d6c3464f71035",
    "decode54-repack": "5c57f82dc51ee6cd80444ef391d0feeb711b1371f23785bd4ce23b6be1291a21",
    "decode54-mapped": "dce4dc92dd4e9982dfe02102826ac88011259e898c413e81608b2264b4fc5c87",
}
SHAPES = {"decode54-smoke": (4, 2, "all"), "decode54": (16, 12, "all"),
          "decode55-long": (64, 16, "all"),
          **{"decode55-"+s: (16, 12, s) for s in ("q4", "q6", "gate", "down4")}}
CASES = {prefix+"-"+w: (*shape, w) for prefix, shape in SHAPES.items() for w in ("repack", "mapped")}
FILES = ("study.py", "measure.inc", "pilot.inc", "strips.hpp", "build.json", "results.py", "test_results.py")
RAW = HERE / "raw"
BUILD = study.load(HERE / "build.json")
PROMPT = "0a7e34b70c39cf620c9e8179fb038b1cd2ffa57123ca81528702cea43346ba23"


def same(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def console(report):
    r, s = report["run"], report["summary"]
    return (f"{r['steps']} steps, repack {r['repack']} scope {r['scope']} logits {r['logits_sha256']}\n"
            f"tokens/s {s['off']['tokens_s']} -> {s['on']['tokens_s']}\n"
            f"wall_ns {s['wall_ns']}\ncpu_ns {s['cpu_ns']}\n").encode()


def check_run(label, report):
    n, pairs, scope, weights = CASES[label]
    study.validate(report)
    need(set(report) == {"meta", "sha256", "events", "run", "summary"} and
         report["sha256"] == BUILD and same(report["meta"], study.META), "Changed setup")
    x = report["run"]
    need(set(x) == set("steps pairs poll scope repack context batch ubatch width prompt greedy "
                       "prompt_sha256 prefill_sha256 logits_sha256 samples".split()), "Run fields")
    need(same([x[k] for k in ("steps","pairs","poll","scope","repack","context","batch","ubatch","width")],
              [n,pairs,50,study.SCOPES[scope],weights=="repack",256,128,128,49155]) and
         x["prompt_sha256"] == PROMPT, "Unexpected case")
    fields = set("on wall_ns cpu_ns runqueue_ns voluntary involuntary minor major worker_calls "
                 "taken pieces rows quantized".split())
    for sample in x["samples"]:
        need(set(sample) == fields and
             all(type(k) is int for k in sample["worker_calls"] +
                 [sample[k] for k in ("taken","pieces","rows","quantized")]), "Worker counters")
    need(same(report["summary"], study.old.summarize(x["samples"], n)), "Trial statistics")
    return x


def verify(packets, complete=False):
    need(set(PILOT) <= set(packets) <= set(CASES), "Missing pilot or unknown run")
    if complete:
        need(set(packets) == set(CASES), "Missing " + ", ".join(sorted(set(CASES)-set(packets))))
    docs = {}
    for label, (n, _, _, weights) in CASES.items():
        if label not in packets:
            continue
        raw, log = packets[label]
        if label in PILOT:
            need(sha256(raw).hexdigest() == PILOT[label], "Changed pilot data")
        report = json.loads(raw, object_pairs_hook=study.old.unique)
        x = check_run(label, report)
        need(console(report) == log, "Transcript differs for " + label)
        ref = docs.get("decode54-smoke-"+weights)
        if ref:
            r = ref["run"]
            need(report["events"] == ref["events"] and x["prefill_sha256"] == r["prefill_sha256"]
                 and x["greedy"][:5] == r["greedy"], "Different dispatch or prompt result")
        if label.startswith("decode55-"):
            r = docs["decode54-"+weights]["run"]
            need(x["greedy"][:17] == r["greedy"] and
                 (n != 16 or x["logits_sha256"] == r["logits_sha256"]), "Changed continuation")
        docs[label] = report
    return docs


def table(docs):
    lines = ["# Granite singleton results", "",
             "A keeps the production scheduler. B divides selected expert rows among the three workers. "
             "Rates are medians per arm. Ratios are medians of A time divided by B time within each pair. "
             "Values above one favor B. The [protocol](README.md) explains the scope and controls.", "",
             "| Layout | Products in B | Steps | A steps/s | B steps/s | Wall (wins) | CPU (wins) | A first | B first | Four trials (wins) |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    checked = 0
    for label, report in docs.items():
        n, p, scope, weights = CASES[label]
        checked += (2*p + 1)*n*49155
        if n == 4:
            continue
        s = report["summary"]
        w, c = s["wall_ns"], s["cpu_ns"]
        lines.append(f"| [{weights}](raw/{label}.json) | {scope} | {n} | {s['off']['tokens_s']:.2f} "
                     f"| {s['on']['tokens_s']:.2f} | {w['paired']:.3f}× ({w['wins']}/{p}) "
                     f"| {c['paired']:.3f}× ({c['wins']}/{p}) | {w['off_first']:.3f}× "
                     f"| {w['on_first']:.3f}× | {w['block_median']:.3f}× ({w['block_wins']}/{p//2}) |")
    lines.extend(["", f"Checked {checked:,} FP32 values across {len(docs)} reports. This count includes "
                  "one B warm-up and every timed A and B trial against each run’s own A reference. "
                  "It counts repeated comparisons. The four-step checks on [repacked](raw/decode54-smoke-repack.json) "
                  "and [mapped](raw/decode54-smoke-mapped.json) weights contribute to coverage only."])
    return ("\n".join(lines)+"\n").encode()


def summaries(packets, complete=False):
    doc = table(verify(packets, complete))
    sums = {f: study.digest(HERE/f) for f in FILES}
    need(sums["build.json"] == "001e3f2bee287cc237572a998b7625d6396b73e0c1261e279b68bfa245d96f90" and
         sums["study.py"] == "f8d7dba5171462db03a1db2b0860ea76a8dbd38802c6a3a95465dbc8355e40c9",
         "Changed launcher or build manifest")
    sums["table.md"] = sha256(doc).hexdigest()
    for name, pair in packets.items():
        for ext, data in zip((".json",".log"),pair,strict=True):
            sums["raw/"+name+ext] = sha256(data).hexdigest()
    return {"table.md":doc, "SHA256SUMS":"".join(f"{sums[k]}  {k}\n" for k in sorted(sums)).encode()}


def pair(path):
    need(path.suffix == ".json" and path.stem in CASES, "Unexpected record " + path.name)
    return path.read_bytes(), path.with_suffix(".log").read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--add", nargs="+", type=Path, help="Original reports with adjacent same-stem logs")
    parser.add_argument("--complete", action="store_true", help="Require all 14 original and follow-up reports")
    args = parser.parse_args()
    packets = {p.stem:pair(p) for p in RAW.glob("*.json")}
    if RAW.exists():
        need(len(list(RAW.iterdir())) == len(packets)*2, "Unexpected raw files")
    if packets or (HERE/"SHA256SUMS").exists():
        for f, content in summaries(packets).items():
            need((HERE/f).read_bytes() == content, "Archive changed " + f)
    merged = dict(packets)
    for path in args.add or []:
        record = pair(path)
        need(record == merged.setdefault(path.stem,record), "Refusing to overwrite " + path.name)
    generated = summaries(merged,args.complete)
    if args.add:
        RAW.mkdir(exist_ok=True)
        for name in merged.keys() - packets.keys():
            for ext, data in zip((".json",".log"),merged[name],strict=True):
                with (RAW/(name+ext)).open("xb") as out:
                    out.write(data)
        for f, content in generated.items():
            (HERE/f).write_bytes(content)
    for f, content in generated.items():
        need((HERE/f).read_bytes() == content, "Derived report " + f)
    print(f"Verified {len(merged)} reports and transcripts.")


if __name__ == "__main__":
    main()
